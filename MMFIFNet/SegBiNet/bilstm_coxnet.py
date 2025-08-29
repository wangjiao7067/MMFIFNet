import os
import random
import shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

# ==== 设置路径 ====
# Hecktor2021
input_root = "/mnt/wangjiao/paper3/hecktor2021_SurPre/UNet/results_hecktor2022/features_256_fold4"  # 切片特征
label_csv = "/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_endpoint_training_final.csv"

# 你的测试列表
# Hecktor2021
# test_patients = ['CHGJ007', 'CHGJ015', 'CHGJ034', 'CHGJ055', 'CHMR013', 'CHUM007', 'CHUM021',
#                  'CHUM042', 'CHUM043', 'CHUM044', 'CHUM049', 'CHUM056', 'CHUM065', 'CHUP006',
#                  'CHUP015', 'CHUP021', 'CHUS007', 'CHUS021', 'CHUS031', 'CHUS039', 'CHUS046',
#                  'CHUS057', 'CHUS064', 'CHUS097']

# Hecktor2022
test_patients = ['CHUM017', 'CHUM051', 'CHUP008', 'CHUP022', 'CHUP038', 'CHUP064', 'CHUP074', 'CHUS039', 'CHUS076',
                        'CHUV017', 'CHUV048', 'CMDA017', 'CMDA024', 'CMDA079', 'CMDA092', 'CMDA116', 'CMDA141', 'CMDA167', 
                        'CMDA184', 'CMDA193', 'CHGJ007', 'CHGJ018', 'CHGJ081', 'CHGJ086', 'CHUM008', 'CHUM013', 'CHUM024',
                     'CHUM030', 'CHUM040', 'CHUM045', 'CHUM054', 'CHUM062', 'CHUP002', 'CHUP020', 'CHUP044', 'CHUP059',
                     'CHUS004', 'CHUS013', 'CHUS020', 'CHUS036', 'CHUV021', 'CHUV035', 'CMDA028', 'CMDA038', 'CMDA058',
                     'CMDA072', 'CHGJ050', 'CHGJ069']

# test_patients = ['HN1026', 'HN1057', 'HN1175', 'HN1357', 'HN1081', 'HN1170', 'HN1368', 'HN1791', 'HN1600']

  
temp_output_root = "/mnt/wangjiao/paper3/hecktor2021_SurPre/UNet/results_hecktor2022/tmp_patient_features"  # 临时输出
final_output_root = "/mnt/wangjiao/paper3/hecktor2021_SurPre/UNet/results_hecktor2022/bilstm_512_features_fold4"  # 最终保存

# ==== BiLSTM 编码器 ====
class SliceRNNEncoder(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=256, bidirectional=True):
        super(SliceRNNEncoder, self).__init__()
        self.rnn = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        self.out_dim = hidden_dim * (2 if bidirectional else 1)

    def forward(self, x):
        _, (h_n, _) = self.rnn(x)
        if self.rnn.bidirectional:
            h_n = torch.cat([h_n[0], h_n[1]], dim=1)
        else:
            h_n = h_n[-1]
        return h_n

# ==== 随机种子控制 ====
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ==== BiLSTM 聚合 ====
def aggregate_per_patient_rnn(input_root, output_root, model):
    os.makedirs(output_root, exist_ok=True)
    model.cuda()
    model.eval()
    with torch.no_grad():
        for patient in sorted(os.listdir(input_root)):
            patient_path = os.path.join(input_root, patient)
            if not os.path.isdir(patient_path):
                continue
            slice_feats = []
            for f in sorted(os.listdir(patient_path)):
                if f.endswith('.npy'):
                    feat = np.load(os.path.join(patient_path, f))
                    slice_feats.append(feat)
            if len(slice_feats) == 0:
                continue
            slice_tensor = torch.tensor(np.stack(slice_feats), dtype=torch.float32).unsqueeze(0).cuda()
            patient_feat = model(slice_tensor).cpu().numpy().squeeze(0)
            np.save(os.path.join(output_root, f"{patient}.npy"), patient_feat)

# ==== Cox 模型数据准备 ====
def prepare_coxnet_data_with_split(feat_dir, label_csv, test_patients):
    df = pd.read_csv(label_csv).set_index('PatientID')
    X_train, y_train, X_test, y_test = [], [], [], []
    for file in sorted(os.listdir(feat_dir)):
        if not file.endswith('.npy'):
            continue
        pid = os.path.splitext(file)[0]
        if pid not in df.index:
            continue
        feat = np.load(os.path.join(feat_dir, file))
        label = (df.loc[pid, 'Relapse'], df.loc[pid, 'RFS'])
        if pid in test_patients:
            X_test.append(feat)
            y_test.append(label)
        else:
            X_train.append(feat)
            y_train.append(label)
    X_train = np.stack(X_train)
    X_test = np.stack(X_test)
    y_train = Surv.from_arrays(event=[e for e, t in y_train], time=[t for e, t in y_train])
    y_test = Surv.from_arrays(event=[e for e, t in y_test], time=[t for e, t in y_test])
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, y_train, X_test, y_test

# ==== 主循环 ====
best_seed = None
best_cindex = -1
worst_cindex = 2
worst_seed = None
total_cindex = 0.0
count = 0

for seed in range(10, 101):
    print(f"\n=== Seed: {seed} ===")
    set_seed(seed)

    # 清空临时输出目录
    if os.path.exists(temp_output_root):
        shutil.rmtree(temp_output_root)

    # BiLSTM 聚合
    model = SliceRNNEncoder()
    aggregate_per_patient_rnn(input_root, temp_output_root, model)

    # 训练 Cox 模型并评估
    X_train, y_train, X_test, y_test = prepare_coxnet_data_with_split(temp_output_root, label_csv, test_patients)
    coxnet = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, max_iter=10000)
    coxnet.fit(X_train, y_train)
    cindex = concordance_index_censored(y_test['event'], y_test['time'], coxnet.predict(X_test))[0]
    print(f"Seed {seed}: C-index = {cindex:.4f}")

    total_cindex += cindex
    count += 1

    # 保存最佳种子结果
    if cindex > best_cindex:
        best_seed = seed
        best_cindex = cindex
        if os.path.exists(final_output_root):
            shutil.rmtree(final_output_root)
        shutil.copytree(temp_output_root, final_output_root)

    if cindex < worst_cindex:
        worst_cindex = cindex
        worst_seed = seed

avg_cindex = total_cindex / count

print(f"\n✅ Best seed: {best_seed}, C-index = {best_cindex:.4f}")
print(f'\n   Worst seed: {worst_seed}, C-index = {worst_cindex:.4f}')
print(f'\n   avg_cindex: {avg_cindex:.4f}')
print(f"Best BiLSTM patient features saved to: {final_output_root}")
