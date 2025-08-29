import os
import random
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from lifelines.utils import concordance_index
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from lifelines import KaplanMeierFitter
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedShuffleSplit
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def cox_ph_loss(pred, durations, events):
    # durations 降序排序（生存时间）
    sorted_idx = torch.argsort(durations, descending=True)
    pred = pred[sorted_idx]
    durations = durations[sorted_idx]
    events = events[sorted_idx]

    # 防止极端负值引起exp为0
    exp_pred = torch.exp(torch.clamp(pred, min=-50.0, max=50.0))
    risk_set = torch.cumsum(exp_pred.flip(dims=(0,)), dim=0).flip(dims=(0,))

    # 避免数值问题
    risk_set = torch.where(risk_set < 1e-7, 1e-7, risk_set)
    log_risk = torch.log(risk_set)
    
    # 计算损失 (仅考虑事件发生的样本)
    diff = pred - log_risk
    loss = -torch.mean(diff[events == 1])
    
    return loss


def ranking_loss(pred, durations, margin=1.0):
    pair_loss = 0
    count = 0
    for i in range(len(pred)):
        for j in range(len(pred)):
            if durations[i] < durations[j]:
                pair_loss += F.relu(margin - (pred[j] - pred[i]))
                count += 1
    return pair_loss / (count + 1e-6)


class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(GATLayer, self).__init__()
        self.W = nn.Linear(in_dim, out_dim)
        self.attn_fc = nn.Linear(2 * out_dim, 1)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x_list):
        h_list = [self.W(x) for x in x_list]  # [B, out_dim]
        n = len(h_list)
        batch_size = h_list[0].shape[0]
        h_stack = torch.stack(h_list, dim=1)  # [B, N, D]

        attn_weights = []
        for i in range(n):
            h_i = h_stack[:, i:i+1, :].expand(-1, n, -1)  # [B, N, D]
            h_j = h_stack  # [B, N, D]
            a_input = torch.cat([h_i, h_j], dim=-1)  # [B, N, 2D]
            e_ij = self.leaky_relu(self.attn_fc(a_input).squeeze(-1))  # [B, N]
            attn_weights.append(e_ij)

        attn_weights = torch.stack(attn_weights, dim=1)  # [B, N, N]
        attn_weights = F.softmax(attn_weights, dim=-1)  # [B, N, N]

        h_agg = torch.bmm(attn_weights, h_stack)  # [B, N, D]
        return [h_agg[:, i, :] for i in range(n)]


class Gate(nn.Module):
    def __init__(self, dim):
        super(Gate, self).__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        g = self.gate(x)
        return g * x  # gated output
    

class ModalityGuidedRefinement(nn.Module):
    def __init__(self, deep_dim, modality_dim, proj_dim=64):
        super().__init__()
        # modality 指导 deep 的 cross attention + gate 控制
        self.deep_proj = nn.Linear(deep_dim, proj_dim)
        self.modality_proj = nn.Linear(modality_dim, proj_dim)

        self.attn = nn.Sequential(
            nn.Linear(proj_dim * 2, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, 1),
            nn.Sigmoid()  # attention gate
        )

        self.out_proj = nn.Sequential(
            nn.Linear(proj_dim, deep_dim),
            nn.ReLU()
        )

    def forward(self, deep_feat, modality_feat):
        # 投影
        d = self.deep_proj(deep_feat)        # [B, D']
        m = self.modality_proj(modality_feat)  # [B, D']
        # 拼接后计算 attention
        fusion = torch.cat([d, m], dim=-1)  # [B, 2D']
        gate = self.attn(fusion)            # [B, 1]
        # 应用 gating 并恢复维度
        refined = self.out_proj(gate * d + (1 - gate) * m)  # [B, D]
        return refined + deep_feat



class GGM_MGA(nn.Module):
    def __init__(self, input_dims, ct_dim, pt_dim, cli_dim, hidden_dim=64, dropout=0.5):
        super(GGM_MGA, self).__init__()

        # 这部分是TME、T3D和T2D的处理
        self.num_modalities = len(input_dims)
        self.proj_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim)
            ) for input_dim in input_dims
        ])

        self.gat = GATLayer(hidden_dim, hidden_dim)

        self.gates = nn.ModuleList([Gate(hidden_dim) for _ in input_dims])

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * self.num_modalities, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout)
        )

        # 这部分是深度特征、放射组学特征和临床特征的处理部分
        # 深度特征128维， CT特征240维， PET特征184维, 但是临床特征维度特别低

        self.refine_ct = ModalityGuidedRefinement(deep_dim=64, modality_dim=ct_dim)
        self.refine_pt = ModalityGuidedRefinement(deep_dim=64, modality_dim=pt_dim)
        # self.refine_cli = ModalityGuidedRefinement(deep_dim=128, modality_dim=cli_dim)
        
        self.out = nn.Sequential(
            nn.Linear(hidden_dim*3, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64)
        )

        self.risk_proj = nn.Linear(64, 1)

    def forward(self, inputs, ct_feat, pt_feat, cli):

        # TME、T3D和T2D的融合
        assert len(inputs) == self.num_modalities
        x_proj = [proj(x) for proj, x in zip(self.proj_layers, inputs)]  # List of [B, D]
        x_gat = self.gat(x_proj)  # List of [B, D] after attention
        x_gated = [gate(x) for gate, x in zip(self.gates, x_gat)]  # List of [B, D]
        x_concat = torch.cat(x_gated, dim=-1)  # [B, D * N]
        x_fused = self.fusion(x_concat)  # [B, D]


        # print(f'x_fused: {torch.mean(x_fused)}, {torch.std(x_fused)} ct_feat: {torch.mean(ct_feat)}, {torch.std(ct_feat)}, \
        #       pt_feat: {torch.mean(pt_feat)}, {torch.std(pt_feat)}, cli: {torch.mean(cli)}, {torch.std(cli)}')

        # 放射组学特征、深度特征和临床特征的融合
        deep_feat1 = self.refine_ct(x_fused, ct_feat)
        deep_feat2 = self.refine_pt(x_fused, pt_feat)
        # deep_feat3 = self.refine_cli(x_fused, cli)

        fused_feat = torch.cat([x_fused, deep_feat1, deep_feat2], dim=-1)
        # print(f'fused_feat: {fused_feat.shape}')

        out = self.out(fused_feat)

        risk = self.risk_proj(out)
        return risk


class GGMDataset(Dataset):
    def __init__(self, tme_path, tumor_3d_path, tumor_2d_path, patients, label_csv, ct_df, pt_df, cli_df, scalers=None):
        super(GGMDataset, self).__init__()

        # ct和pt的放射组学特征在表格里,需要事先处理,先不用,先用个简单的
        # self.ct_rad_path = ct_rad_path
        # self.pt_rad_path = pt_rad_path

        self.tme_path = tme_path
        self.tumor_3d_path = tumor_3d_path
        self.tumor_2d_path = tumor_2d_path
        self.patients = patients
        self.label_csv = label_csv
        self.df = pd.read_csv(label_csv).set_index('PatientID')
        self.ct_df = ct_df
        self.pt_df = pt_df
        self.cli_df = cli_df

        # 加载所有数据用于标准化
        self.scalers = scalers or self._fit_scalers()

        # 添加事件比例检查
        event_counts = self.df['Relapse'].value_counts()
        
    
    def _fit_scalers(self):
        scalers = {}
        for name, path in zip(['tme', 't3d', 't2d'], [self.tme_path, self.tumor_3d_path, self.tumor_2d_path]):
            features = [np.load(os.path.join(path, pid + '.npy')) for pid in self.patients]
            scaler = StandardScaler().fit(np.vstack(features))
            scalers[name] = scaler


        # 为ct_df和pt_df构造scaler
        ct_feats = self.ct_df.loc[self.patients].values
        pt_feats = self.pt_df.loc[self.patients].values
        scalers['ct'] = StandardScaler().fit(ct_feats)
        scalers['pt'] = StandardScaler().fit(pt_feats)

        return scalers
    


    def __len__(self):
        return len(self.patients)

    def __getitem__(self, idx):

        pid = self.patients[idx]

        # 记载.npy模态
        tme = np.load(os.path.join(self.tme_path, pid + '.npy'))
        t3d = np.load(os.path.join(self.tumor_3d_path, pid + '.npy'))
        t2d = np.load(os.path.join(self.tumor_2d_path, pid + '.npy'))

        # 标准化
        tme = self.scalers['tme'].transform(tme.reshape(1, -1))[0]
        t3d = self.scalers['t3d'].transform(t3d.reshape(1, -1))[0]
        t2d = self.scalers['t2d'].transform(t2d.reshape(1, -1))[0]

        # 加载并标准化CT和PET放射组学特征
        ct_feat = self.ct_df.loc[pid].values.reshape(1, -1)
        pt_feat = self.pt_df.loc[pid].values.reshape(1, -1)
        ct_feat = self.scalers['ct'].transform(ct_feat)[0]
        pt_feat = self.scalers['pt'].transform(pt_feat)[0]
        cli_feat = self.cli_df.loc[pid].values.astype(np.float32)

        # 标签处理
        event = self.df.loc[pid, 'Relapse']
        duration = max(0.1, self.df.loc[pid, 'RFS'])  # 避免0生存时间
        label = torch.tensor([event, duration], dtype=torch.float32)

        return (tme.astype(np.float32), t3d.astype(np.float32), t2d.astype(np.float32), 
                ct_feat.astype(np.float32), pt_feat.astype(np.float32), cli_feat, label)



def plot_km(durations, events, preds, save_path):

    durations = np.array(durations)
    events = np.array(events)
    preds = np.array(preds)

    if len(np.unique(events)) == 1:
        print('警告: 当前数据无事件发生, 无法绘制KM曲线')
        return

    median = np.median(preds)
    group_low = preds <= median
    group_high = preds > median

    kmf = KaplanMeierFitter()
    plt.figure()

    kmf.fit(durations[group_low], event_observed=events[group_low], label='Low-Risk')
    kmf.plot()
    kmf.fit(durations[group_high], event_observed=events[group_high], label='High-Risk')
    kmf.plot()

    plt.title('Kaplan-Meier Curve')
    plt.xlabel('Time')
    plt.ylabel('Survival Probability')
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()



def train(model, loader, optimizer, epoch):
    model.train()
    total_loss = 0

    for tme, t3d, t2d, ct, pt, cli, labels in loader:

        tme, t3d, t2d, labels = tme.float().cuda(), t3d.float().cuda(), t2d.float().cuda(), labels.cuda()
        ct, pt, cli = ct.cuda(), pt.cuda(), cli.cuda()
        events = labels[:, 0]
        durations = labels[:, 1]

        # 计算预测值和损失
        preds = model([tme, t3d, t2d], ct, pt, cli)
        
        # 组合损失
        cox_loss = cox_ph_loss(preds, durations, events)
        loss = cox_loss + 0.1 * ranking_loss(preds, durations)

        if torch.isnan(loss): continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)  # 梯度裁剪
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, n_bootstrap=100):
    model.eval()
    all_preds, all_durations, all_events = [], [], []
    with torch.no_grad():
        for tme, t3d, t2d, ct, pt, cli, labels in loader:
            tme, t3d, t2d, labels = tme.float().cuda(), t3d.float().cuda(), t2d.float().cuda(), labels.cuda()
            ct, pt, cli = ct.float().cuda(), pt.float().cuda(), cli.float().cuda()
            events = labels[:, 0].cpu().numpy()
            durations = labels[:, 1].cpu().numpy()

            preds = model([tme, t3d, t2d], ct, pt, cli)
            all_preds.extend(preds.cpu().numpy())
            all_durations.extend(labels[:, 1].cpu().numpy())
            all_events.extend(labels[:, 0].cpu().numpy())

    # 先检查原始数据的可计算性
    try:
        origin_cindex = concordance_index(all_durations, -np.array(all_preds), all_events)
    except ZeroDivisionError:
        print('警告: 原始数据无有效配对, 检查数据！')
        return 0.5, 0, all_preds, all_durations, all_events  # 返回中性值
    
    # Bootstrap重采样评估（添加异常处理）
    c_indices = []
    for _ in range(n_bootstrap):
        try:
            idx = np.random.choice(len(all_preds), size=len(all_preds), replace=True)
            bs_cindex = concordance_index(
                np.array(all_durations)[idx],
                -np.array(all_preds)[idx],
                np.array(all_events)[idx]
            )
            c_indices.append(bs_cindex)
        except ZeroDivisionError:
            continue  # 跳过无效采样
    
    if not c_indices:  # 所有采样都无效
        return origin_cindex, 0, all_preds, all_durations, all_events
    
    return np.mean(c_indices), np.std(c_indices), np.array(all_preds).squeeze(), np.array(all_durations).squeeze(), np.array(all_events).squeeze()


def check_data_sanity(loader):
    for _, _, _, _, _, _, labels in loader:
        durations, events = labels[:, 1], labels[:, 0]
        if torch.all(events == 0):
            raise ValueError("数据集中所有样本均为删失数据！")
        if torch.min(durations) <= 0:
            raise ValueError("存在非正生存时间！")
        

def calculate_event_ratio(loader):
    """计算训练集中事件样本的比例"""
    total_events = 0
    total_samples = 0

    for _, _, _, _, _, _, labels in loader:
        events = labels[:, 0]  # 事件指示器（0=删失，1=事件发生）
        total_events += events.sum().item()
        total_samples += len(events)
    
    # 避免除以零
    if total_samples == 0:
        return 0.0
    
    return total_events / total_samples


def create_weighted_sampler(dataset):
    """创建加权采样器，增加事件样本的采样概率"""
    # 收集所有事件标签
    all_events = []
    
    for i in range(len(dataset)):
        _, _, _, label = dataset[i]
        all_events.append(label[0].item())  # 事件指示器
        
    # 计算类别权重（事件样本权重更高）
    class_weights = []
    for event in all_events:
        # 事件样本权重=3， 删失样本权重=1
        weight = 3.0 if event == 1 else 1.0
        class_weights.append(weight)

    # 创建采样器
    return torch.utils.data.WeightedRandomSampler(
        weights=class_weights,
        num_samples=len(dataset),
        replacement=True
    )



# ================== 主训练循环 ==================
if __name__ == "__main__":

    tme_path = '/mnt/wangjiao/paper3/hecktor2021_SurPre/Autoencoder/results_hecktor2022/fold0_sesmae_patient_features'
    tumor_3d_path = '/mnt/wangjiao/paper3/hecktor2021_SurPre/SEUNet/results_hecktor2022/fold0_patient_features'
    tumor_2d_path = '/mnt/wangjiao/paper3/hecktor2021_SurPre/UNet/results_hecktor2022/bilstm_256_features_fold0'
    patients = [file[0:7] for file in os.listdir(tumor_3d_path)]
    label_csv = "/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_endpoint_training_final.csv"
    ct_rad_path = '/mnt/wangjiao/paper3/data/hecktor2022/Hecktor2022_CT_Radiomics_filtered.xlsx'
    pt_rad_path = '/mnt/wangjiao/paper3/data/hecktor2022/Hecktor2022_PET_Radiomics_filtered.xlsx'
    clinical_path = '/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_clinical_info_final.csv'

    # fold_path = '/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_patient_folds.csv'
    # fold_df = pd.read_csv(fold_path)
    # test_patients = fold_df[fold_df['Fold'] == 4]['PatientID'].tolist()


    test_patients = ['CHUM017', 'CHUM051', 'CHUP008', 'CHUP022', 'CHUP038', 'CHUP064', 'CHUP074', 'CHUS039', 'CHUS076',
                        'CHUV017', 'CHUV048', 'CMDA017', 'CMDA024', 'CMDA079', 'CMDA092', 'CMDA116', 'CMDA141', 'CMDA167', 
                        'CMDA184', 'CMDA193', 'CHGJ007', 'CHGJ018', 'CHGJ081', 'CHGJ086', 'CHUM008', 'CHUM013', 'CHUM024',
                     'CHUM030', 'CHUM040', 'CHUM045', 'CHUM054', 'CHUM062', 'CHUP002', 'CHUP020', 'CHUP044', 'CHUP059',
                     'CHUS004', 'CHUS013', 'CHUS020', 'CHUS036', 'CHUV035', 'CMDA028', 'CMDA038', 'CMDA058',
                     'CMDA072', 'CHGJ050', 'CHGJ069']

    trainval_patients = list(set(patients) - set(test_patients))
    train_patients, val_patients = train_test_split(trainval_patients, test_size=0.2, random_state=42)

    label_df = pd.read_csv(label_csv).set_index('PatientID')

    # 获取事件标签
    event_labels = [label_df.loc[pid, 'Relapse'] for pid in trainval_patients]

    # 使用分层抽样
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_idx, val_idx in splitter.split(trainval_patients, event_labels):
        train_patients = [trainval_patients[i] for i in train_idx]
        val_patients = [trainval_patients[i] for i in val_idx]

    
    # 加载放射组学特征
    ct_rad = pd.read_excel(ct_rad_path, index_col='PatientID')
    pt_rad = pd.read_excel(pt_rad_path, index_col='PatientID')

    # 加载临床数据
    clinical_df = pd.read_csv(clinical_path).set_index('PatientID')
    # 保证与患者列表匹配
    clinical_df = clinical_df.loc[patients]

    # 特征列
    categorical_cols = clinical_df.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = clinical_df.select_dtypes(include=[np.number]).columns.tolist()

    # 保留Progression / PFS 用于label，其余作为特征
    label_cols = ['Relapse', 'RFS']
    feature_cols = [col for col in clinical_df.columns if col not in label_cols]

    # 构建预处理器
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), [col for col in feature_cols if col in numerical_cols]),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), [col for col in feature_cols if col in categorical_cols])
    ])

    X_clinical_all = preprocessor.fit_transform(clinical_df[feature_cols])

    # 转换为DataFrame，行索引对齐
    clinical_processed_df = pd.DataFrame(X_clinical_all, index=clinical_df.index)

    # 创建 Dataset 和 DataLoader
    train_dataset = GGMDataset(tme_path, tumor_3d_path, tumor_2d_path, train_patients, label_csv, ct_rad, pt_rad, clinical_processed_df)
    val_dataset = GGMDataset(tme_path, tumor_3d_path, tumor_2d_path, val_patients, label_csv, ct_rad, pt_rad, clinical_processed_df)
    test_dataset = GGMDataset(tme_path, tumor_3d_path, tumor_2d_path, test_patients, label_csv, ct_rad, pt_rad, clinical_processed_df)

    train_loader = DataLoader(train_dataset, batch_size=12, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=12, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=12, shuffle=False, num_workers=4)

    # 数据检查
    # check_data_sanity(train_loader)
    # check_data_sanity(val_loader)
    # check_data_sanity(test_loader)


    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    ct_dim = 195
    pt_dim = 148
    cli_dim = clinical_processed_df.shape[1]

    model = GGM_MGA(input_dims=[128, 256, 256], ct_dim=ct_dim, pt_dim=pt_dim, cli_dim=cli_dim).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=8e-5,  weight_decay=1e-5)
    # 使用ReduceLROnPlateau学习率调度
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=20, verbose=True
    )
    # scheduler = CosineAnnealingLR(optimizer, T_max=40, eta_min=1e-6)

    event_ratio = calculate_event_ratio(train_loader)

    # 当事件极少时使用加权采样
    if event_ratio < 0.05:
        print('事件比例低于5%, 启用加权采样器')
        sampler = create_weighted_sampler(train_dataset)
        train_loader = DataLoader(
            train_dataset,
            batch_size=12,
            sampler=sampler,
            num_workers=4
        )

    best_cindex = 0
    patience = 20
    counter = 0

    for epoch in range(1, 81):

        # 训练过程(需要修改train函数签名)
        train_loss = train(model, train_loader, optimizer, epoch)
        val_cindex, val_std, _, _, _ = evaluate(model, val_loader)

        # 针对ReduceLROnPlateau
        scheduler.step(val_cindex)

        # 针对CosineAnnealingLR
        # scheduler.step()


        if epoch % 5 == 0:
            plot_km(durs, evts, preds, save_path=f'/mnt/wangjiao/paper3/hecktor2021_SurPre/MoEs/results/hecktor2022/tme_t3d_t2d_km_curve_{epoch}.png')

        
        if val_cindex > best_cindex:
            best_cindex = val_cindex
            counter = 0
            torch.save(model.state_dict(), '/mnt/wangjiao/paper3/hecktor2021_SurPre/MoEs/results/hecktor2022/best_ggm_mga.pth')

            # 使用Bootstrap评估
            test_cindex, test_std, preds, durs, evts = evaluate(model, test_loader)

            print(f'Epoch {epoch}: Loss={train_loss:.4f} | '
                f'Val C-index={val_cindex:.3f}±{val_std:.3f} | '
                f'Test C-index={test_cindex:.3f}±{test_std:.3f}')
        else:
            counter += 1
            if counter >= patience:
                print('早停触发，恢复最后模型')
                model.load_state_dict(torch.load('/mnt/wangjiao/paper3/hecktor2021_SurPre/MoEs/results/hecktor2022/best_ggm_mga.pth'))
                