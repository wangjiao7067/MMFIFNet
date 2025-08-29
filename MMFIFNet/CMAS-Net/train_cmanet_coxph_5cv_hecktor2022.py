import os
import csv
import torch
import argparse
import numpy as np
import pandas as pd
import torch.nn as nn
import SimpleITK as sitk
from thop import profile
import matplotlib.pyplot as plt
import torch.nn.functional as F
from scipy.ndimage import binary_dilation
from ptflops import get_model_complexity_info
from lifelines.utils import concordance_index 
from sklearn.compose import ColumnTransformer   
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import Dataset, DataLoader
from torch.nn.modules.loss import CrossEntropyLoss
from sklearn.model_selection import train_test_split
from medpy import metric

from Hecktor_Dataset_cmasnet import HecktorDataset
from cmas_net import CMASNet



class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        # original target is one_hot, so the code can be ignored
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())
        class_wise_dice = []
        loss = 0.0

        for i in range(0, self.n_classes):
#             print('target[:, i]:', torch.unique(target[:, i]))
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes
    

# ==== 1. 自定义 CoxPH 损失 ====
class CoxPHLoss(nn.Module):
    def forward(self, risk_scores, event, durations):
        # 负对数偏似然损失（partial log-likelihood）
        # risk_scores: shape (B,)
        sorted_indices = torch.argsort(durations, descending=True)
        event = event[sorted_indices]
        risk_scores = risk_scores[sorted_indices]

        hazard_ratio = torch.exp(risk_scores)
        log_cum_hazard = torch.log(torch.cumsum(hazard_ratio, dim=0) + 1e-8)
        log_cum_hazard = torch.nan_to_num(log_cum_hazard, nan=0.0, posinf=0.0, neginf=0.0)
        diff = risk_scores - log_cum_hazard
        loss = -torch.sum(diff[event == 1]) / (event == 1).sum().clamp(min=1)
        return loss
    


class CoxPredictor(nn.Module):
    def __init__(self, cmasnet, latent_dim=496):  # 临床调制注意力分割网络的latent_dim=496
        super(CoxPredictor, self).__init__()
        self.cmasnet = cmasnet  # use pretrained encoder 
        # self.cox_layer = nn.Linear(latent_dim, 1)

        self.cox_layer = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x, cli):
        feature, segmentation = self.cmasnet(x, cli)  # freeze encoder
        return self.cox_layer(feature)
    

def evaluate_cindex(model, data_loader):
    model.eval()
    all_risks, all_events, all_pfs = [], [], []

    with torch.no_grad():
        for ct_pt, gt, cli, event, time, patient_name in data_loader:
            ct_pt, cli = ct_pt.cuda(), cli.cuda()
            risk = model(ct_pt, cli).squeeze().cpu().numpy()
            risk = np.atleast_1d(risk) 
            all_risks.extend(risk)
            all_events.extend(event.numpy())
            all_pfs.extend(time.numpy())

    c_index = concordance_index(all_pfs, -np.array(all_risks), all_events)
    return c_index


def save_log(log_path, log_data, header=None):
    write_header = not os.path.exists(log_path)
    with open(log_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header and header:
            writer.writerow(header)
        writer.writerow(log_data)


def build_data_lists(root_path, patient_ids, survival_file):
    ct_paths = [os.path.join(root_path, p, f"{p}_ct.nii.gz") for p in patient_ids]
    pt_paths = [os.path.join(root_path, p, f"{p}_pt.nii.gz") for p in patient_ids]
    gt_paths = [os.path.join(root_path, p, f"{p}_gt.nii.gz") for p in patient_ids]
    event_list = [survival_file.loc[p, 'Relapse'] for p in patient_ids]
    pfs_list = [survival_file.loc[p, 'RFS'] for p in patient_ids]
    return ct_paths, pt_paths, gt_paths, event_list, pfs_list


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum()>0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    elif pred.sum() > 0 and gt.sum()==0:
        return 1, 0
    else:
        return 0, 0

def main(args, train_patients, test_patients, fold):
    
    root_path = args.root_path 

    os.makedirs(args.ckpt, exist_ok=True)
    log_path = os.path.join(args.ckpt, 'fold'+str(fold), 'train_log_cmasnet.csv')
    
    valid_patients = test_patients

    # patients = os.listdir(root_path)
    # all_train_patients = list(set(patients) - set(test_patients))
    # print('train patinets num:', len(all_train_patients))

    # # Split train into train + valid
    # train_patients, valid_patients = train_test_split(all_train_patients, test_size=0.1, random_state=42)
    print('Train:', len(train_patients), '| Valid:', len(valid_patients))

    survival_path = args.survival_path
    survival_file = pd.read_csv(survival_path, index_col='PatientID')

    # 临床特征预处理
    # 加载临床数据
    clinical_df = pd.read_csv(args.clinical_path).set_index('PatientID')
    patients = os.listdir(args.root_path)

    # 保证与患者列表匹配
    clinical_df = clinical_df.loc[patients]

    # 强制转换数值列
    clinical_df['Age'] = pd.to_numeric(clinical_df['Age'], errors='coerce')

    # 特征列
    categorical_cols = clinical_df.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = clinical_df.select_dtypes(include=[np.number]).columns.tolist()

    # 保留Progression / PFS 用于label，其余作为特征
    # label_cols = ['Progression', 'target']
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


    train_ct_paths, train_pt_paths, train_gt_paths, train_event_list, train_pfs_list = build_data_lists(args.root_path, train_patients, survival_file)
    valid_ct_paths, valid_pt_paths, valid_gt_paths, valid_event_list, valid_pfs_list = build_data_lists(args.root_path, valid_patients, survival_file)


    train_dataset = HecktorDataset(train_ct_paths, train_pt_paths, train_gt_paths, train_event_list, train_pfs_list, clinical_processed_df)
    valid_dataset = HecktorDataset(valid_ct_paths, valid_pt_paths, valid_gt_paths, valid_event_list, valid_pfs_list, clinical_processed_df)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=True)    


    dice_loss = DiceLoss(n_classes=2)
    ce_loss = CrossEntropyLoss()
    cmasnet = CMASNet().cuda()
    optimizer = torch.optim.Adam(cmasnet.parameters(), lr=1e-4)

    # 重建任务是计算重建误差，那么分割任务是不是应该计算dice
    best_val_dice = 0.0

    for epoch in range(args.cmasnet_epochs):
        cmasnet.train()
        epoch_loss = 0.0
        count = 0
        for ct_pt_tensor, gt_tensor, cli_feat, event, time, patient_name in train_loader:
            ct_pt_tensor, gt_tensor, cli_tensor = ct_pt_tensor.cuda(), gt_tensor.cuda(), cli_feat.cuda()
            # print(f'gt_tensor min:{torch.min(gt_tensor)} | gt_tensor max: {torch.max(gt_tensor)}')
            feture, segmentation = cmasnet(ct_pt_tensor, cli_tensor)

            loss_dice = dice_loss(segmentation, gt_tensor, softmax=True)
            loss_ce = ce_loss(segmentation, gt_tensor[:].long())
            loss = 0.4 * loss_ce + 0.6 * loss_dice
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            count += 1
        
        # 添加验证部分
        cmasnet.eval()
        val_loss = 0.0 
        val_dice = 0.0
        val_hd95 = 0.0
        with torch.no_grad():
            val_count = 0
            for ct_pt, gt, cli, event, time, patient_name in valid_loader:
                ct_pt, gt, cli, event, time = ct_pt.cuda(), gt.cuda(), cli.cuda(), event.cuda(), time.cuda()
                feature, segmentation = cmasnet(ct_pt, cli)

                val_loss_dice = dice_loss(segmentation, gt, softmax=True)
                val_loss_ce = ce_loss(segmentation, gt[:].long())
                loss = 0.4 * val_loss_ce + 0.6 * val_loss_dice

                val_loss += loss.item()

                prediction = torch.argmax(torch.softmax(segmentation, dim=1), dim=1).squeeze(0)
                prediction = prediction.cpu().detach().numpy()
                gt = gt.squeeze(0).cpu().detach().numpy()
                dice, hd95 = calculate_metric_percase(prediction==1, gt==1)
                
                val_dice += dice
                val_hd95 += hd95
                val_count += 1

        avg_loss = epoch_loss / count
        avg_val_loss = val_loss / val_count
        avg_val_dice = val_dice / val_count
        avg_val_hd95 = val_hd95 / val_count
        print(f'[CMASNet Epoch {epoch+1} / {args.cmasnet_epochs}] | Train Loss: {avg_loss:.4f} | Valid Loss:{avg_val_loss:.4f} | Valid Dice:{avg_val_dice:.4f} | Valid HD95:{avg_val_hd95:.4f}')
        save_log(log_path, ['CMASNet', epoch+1, avg_loss, avg_val_loss, avg_val_dice, avg_val_hd95, '', '', ''],
                 header=['Stage', 'Epoch', 'TrainLoss', 'ValidLoss', 'ValidDice', 'ValidHD95', 'CoxLoss', 'TrainCIndex', 'TestCIndex'])

        # 保存seunet
        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            torch.save(cmasnet.state_dict(), os.path.join(args.ckpt, 'fold'+str(fold), 'best_cmasnet.pth'))

    # 保存最后一轮seunet模型
    torch.save(cmasnet.state_dict(), os.path.join(args.ckpt, 'fold'+str(fold), 'final_cmasnet.pth'))

    # 微调CoxPH模型
    # 加载seunet模型并冻结
    cmasnet_frose = CMASNet().cuda()
    cmasnet_frose.load_state_dict(torch.load(os.path.join(args.ckpt, 'fold'+str(fold), 'best_cmasnet.pth')))
    for param in cmasnet_frose.parameters():
        param.require_grad = False

    model = CoxPredictor(cmasnet_frose).cuda()
    optimizer = torch.optim.Adam(model.cox_layer.parameters(), lr=1e-4)
    criterion = CoxPHLoss()

    # 添加： 初始化best c-index 变量与模型保存路径
    best_valid_cindex = -1
    test_cindex = 0.0

    # Cox训练循环
    for epoch in range(args.cox_epochs):
        model.train()
        for ct_pt, gt, cli, event, time, patient_name in train_loader:
            ct_pt, gt, cli, event, time = ct_pt.cuda(), gt.cuda(), cli.cuda(), event.cuda(), time.cuda()

            risk_pred = model(ct_pt, cli)
            loss = criterion(risk_pred, event, time)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 每个epoch后计算训练/测试集上的c-index
        train_cindex = evaluate_cindex(model, train_loader)
        valid_cindex = evaluate_cindex(model, valid_loader)

        if valid_cindex > best_valid_cindex:
            best_valid_cindex = valid_cindex
            best_coxph_state = model.state_dict()
            torch.save(best_coxph_state, os.path.join(args.ckpt, 'fold'+str(fold), 'best_cmasnet_coxph.pth'))
        print(f'[Epoch {epoch+1}/{args.cox_epochs}] Loss: {loss.item():.4f} | Train C-index: {train_cindex:.4f} | Valid C-index:{valid_cindex:.4f}')
        save_log(log_path, ['Cox', epoch+1, '', '', '', loss.item(), train_cindex, valid_cindex])


# 导入核心训练流程
def run_cross_validation():
    folds_df = pd.read_csv(args.folds) 
    all_folds = sorted(folds_df['Fold'].unique())

    for fold in all_folds:
        print(f'======== Fold {fold} =========')

        test_patients = folds_df[folds_df['Fold'] == fold]['PatientID'].tolist()
        train_patients = folds_df[folds_df['Fold'] != fold]['PatientID'].tolist()

        # 创建保存路径
        args_fold_ckpt = os.path.join(args.ckpt, f'fold{fold}')
        os.makedirs(args_fold_ckpt, exist_ok=True)

        # 调用主训练流程
        main(args, train_patients, test_patients, fold)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='CMASNet and CoxPH to prediction surival')
    parser.add_argument('--network', default='CMASNet_CoxPH', help='Autoencoder and CoxPH')
    parser.add_argument('--root_path', default='/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_resampled96',
                        help='root directory of train and test data')
    parser.add_argument('--survival_path', default='/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_endpoint_training.csv',
                        help='survival file path')
    parser.add_argument('--clinical_path', default='/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_clinical_info_final.csv',
                        help='clinical file path')
    parser.add_argument('--ckpt', default='/mnt/wangjiao/paper3/hecktor2021_SurPre/CMASNet/results_hecktor2022',
                        help='folder to output checkpoints')
    parser.add_argument('--folds', default='/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_patient_folds.csv',
                        help='split 5 folds')
    parser.add_argument('--cmasnet_epochs', type=int, default=300, help='number of epochs to train autoencoder')
    parser.add_argument('--cox_epochs', type=int, default=50, help='number of epochs to train CoxPH')
    parser.add_argument('--batch_size', type=int, default=4, help='input batch size for training')
    parser.add_argument('--lr_rate', type=float, default=1e-4, help='learning rate')

    args = parser.parse_args()


    run_cross_validation()