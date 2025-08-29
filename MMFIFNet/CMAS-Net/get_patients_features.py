import os
import torch
import argparse
import numpy as np
import pandas as pd
import torch.nn as nn
import SimpleITK as sitk
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cmas_net import CMASNet
from Hecktor_Dataset_cmasnet import HecktorDataset


def build_data_lists(root_path, patient_ids, survival_file):
    ct_paths = [os.path.join(root_path, p, f"{p}_ct.nii.gz") for p in patient_ids]
    pt_paths = [os.path.join(root_path, p, f"{p}_pt.nii.gz") for p in patient_ids]
    gt_paths = [os.path.join(root_path, p, f"{p}_gt.nii.gz") for p in patient_ids]
    # Hecktor2021
    # event_list = [survival_file.loc[p, 'Progression'] for p in patient_ids]
    # pfs_list = [survival_file.loc[p, 'Progression free survival'] for p in patient_ids]
    # Hecktor2022
    # event_list = [survival_file.loc[p, 'Relapse'] for p in patient_ids]
    # pfs_list = [survival_file.loc[p, 'RFS'] for p in patient_ids]
    # HN1
    event_list = [survival_file.loc[p, 'os event'] for p in patient_ids]
    pfs_list = [survival_file.loc[p, 'os time'] for p in patient_ids]

    return ct_paths, pt_paths, gt_paths, event_list, pfs_list




def main(args):

    # 所有病人
    patients = os.listdir(args.root_path)
    print('len(patients):', len(patients))

    survival_path = args.survival_path
    survival_file = pd.read_csv(survival_path, index_col='id')

    # 临床特征预处理
    # 加载临床数据
    clinical_df = pd.read_csv(args.clinical_path).set_index('id')
    patients = os.listdir(args.root_path)

    # 保证与患者列表匹配
    clinical_df = clinical_df.loc[patients]

    # 强制转换数值列
    clinical_df['Age'] = pd.to_numeric(clinical_df['Age'], errors='coerce')

    # 特征列
    categorical_cols = clinical_df.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = clinical_df.select_dtypes(include=[np.number]).columns.tolist()

    # 保留Progression / PFS 用于label，其余作为特征
    # Hecktor2021
    # label_cols = ['Progression', 'target']
    # Hecktor2022
    # label_cols = ['Relapse', 'RFS']
    # HN1
    label_cols = ['os event', 'os time']
    feature_cols = [col for col in clinical_df.columns if col not in label_cols]

    # 构建预处理器
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), [col for col in feature_cols if col in numerical_cols]),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), [col for col in feature_cols if col in categorical_cols])
    ])

    X_clinical_all = preprocessor.fit_transform(clinical_df[feature_cols])

    # 转换为DataFrame，行索引对齐
    clinical_processed_df = pd.DataFrame(X_clinical_all, index=clinical_df.index)


    ct_paths, pt_paths, gt_paths, events_list, pfs_list = build_data_lists(args.root_path, patients, survival_file)
    
    data_set = HecktorDataset(ct_paths, pt_paths, gt_paths, events_list, pfs_list, clinical_processed_df)
    data_loader = DataLoader(data_set, batch_size=1, shuffle=False)

    cmasnet = CMASNet().cuda()
    state_dict = torch.load(args.ckpt)

    cmasnet.load_state_dict(state_dict)
    for param in cmasnet.parameters():
        param.require_grad = False
    
    with torch.no_grad():
        for image, mask, cli, event, time, patient_name in data_loader:
            image, mask, cli = image.cuda(), mask.cuda(), cli.cuda()
            feature, segmentation = cmasnet(image, cli)
            feature = feature.squeeze(0).cpu().detach().numpy()
            # print('index:', index[0])
            np.save(os.path.join(args.feature_path, patient_name[0]+'.npy'), feature)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='get 3D tumor feature')
    parser.add_argument('--network', default='CMASNet', help='UNet to extract feature')
    parser.add_argument('--root_path', default='/mnt/wangjiao/paper3/data/maastro/HN1_nii_96',
                        help='root directory of train and test data')
    parser.add_argument('--ckpt', default='/mnt/wangjiao/paper3/hecktor2021_SurPre/CMASNet/results_hn1/fold4/best_cmasnet.pth',
                        help='model path')
    parser.add_argument('--clinical_path', default='/mnt/wangjiao/paper3/data/maastro/clinical_os_feature.csv',
                        help='clinical file path')
    parser.add_argument('--survival_path', default='/mnt/wangjiao/paper3/data/maastro/clinical_os_feature.csv',
                        help='survival file path')
    parser.add_argument('--feature_path', default='/mnt/wangjiao/paper3/hecktor2021_SurPre/CMASNet/results_hn1/fold4_patient_features',
                        help='folder to save features')
    
    args = parser.parse_args()

    main(args, )