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
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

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



class Encoder3D(nn.Module):
    def __init__(self, latent_dim=128):
        super(Encoder3D, self).__init__()

        self.encoder = nn.Sequential(
            nn.Conv3d(2, 8, kernel_size=3, stride=2, padding=1),  # -> (8, 48, 48, 48)
            nn.ReLU(),
            nn.Conv3d(8, 16, kernel_size=3, stride=2, padding=1),  # -> (16, 24, 24, 24)
            nn.ReLU(),
            nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1),  # -> (32, 12, 12, 12)
            nn.ReLU(),
            nn.Conv3d(32, 32, kernel_size=3, stride=2, padding=1),  # -> (64, 6, 6, 6)
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((4, 4, 4))  # -> (32, 4, 4, 4)
        )
        self.fc = nn.Linear(32 * 4 * 4 * 4, 128)

    def forward(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        # print('x.shape:', x.shape)
        return self.fc(x)


class Decoder3D(nn.Module):
    def __init__(self, latent_dim=128, output_shape=(1, 64, 64, 64)):
        super(Decoder3D, self).__init__()

        self.init_shape = (32, 6, 6, 6)  # upsample target
        self.fc = nn.Linear(latent_dim, 32 * 6 * 6 * 6)

        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(32, 32, kernel_size=4, stride=2, padding=1),  # 12
            nn.ReLU(),
            nn.ConvTranspose3d(32, 16, kernel_size=4, stride=2, padding=1),  # 24
            nn.ReLU(),
            nn.ConvTranspose3d(16, 8, kernel_size=4, stride=2, padding=1),   # 48
            nn.ReLU(),
            nn.ConvTranspose3d(8, 2, kernel_size=4, stride=2, padding=1),    # 96
            nn.Sigmoid()
        )
    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 32, 6, 6, 6)
        return self.decoder(x)


class Autoencoder3D(nn.Module):
    def __init__(self, latent_dim=128):
        super(Autoencoder3D, self).__init__()
        self.encoder = Encoder3D(latent_dim)
        self.decoder = Decoder3D(latent_dim)

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon


class CoxPredictor(nn.Module):
    def __init__(self, encoder, latent_dim=128):
        super(CoxPredictor, self).__init__()
        self.encoder = encoder  # use pretrained encoder
        self.cox_layer = nn.Linear(latent_dim, 1)

    def forward(self, x):
        z = self.encoder(x)  # freeze encoder
        return self.cox_layer(z)


# ==== 3. 数据集示例 ====
class SurvDataset(Dataset):
    def __init__(self, ct_paths, pt_paths, gt_paths, event_list, pfs_list, peri_margin_mm=8, spacing=[1.0, 1.0, 1.0], crop_size=(96, 96, 96)):
        super(SurvDataset, self).__init__()
        self.ct_paths = ct_paths
        self.pt_paths = pt_paths
        self.gt_paths = gt_paths

        self.event = event_list
        self.pfs = pfs_list

        self.peri_margin_mm = peri_margin_mm
        self.spacing = spacing
        self.crop_size = crop_size

    def __len__(self):
        return len(self.ct_paths)

    def __getitem__(self, idx):
        ct_path = self.ct_paths[idx]      # (1, D, H, W)
        ct_itk = sitk.ReadImage(ct_path)
        ct_npy = sitk.GetArrayFromImage(ct_itk)
        ct_npy = (ct_npy - np.min(ct_npy)) / (np.max(ct_npy) - np.min(ct_npy) + 1e-8)


        pt_path = self.pt_paths[idx]
        pt_itk = sitk.ReadImage(pt_path)
        pt_npy = sitk.GetArrayFromImage(pt_itk)
        pt_npy = (pt_npy - np.min(pt_npy)) / (np.max(pt_npy) - np.min(pt_npy) + 1e-8) 


        gt_path = self.gt_paths[idx]
        gt_itk = sitk.ReadImage(gt_path)
        gt_npy = sitk.GetArrayFromImage(gt_itk)

        # Calculate voxel radius for dilation based on spacing  根据间距计算扩张的体素半径
        # 体素间距都为1，扩张5mm，相当于5个体素
        margin_voxels = [int(self.peri_margin_mm / s) for s in self.spacing]
        dilation_radius = max(margin_voxels)  # isotropic dilation

        # Create peritumoral mask (dilated - tumor)  创建肿瘤周围掩膜（扩张-肿瘤）
        tumor_mask = gt_npy > 0
        peri_mask = binary_dilation(tumor_mask, iterations=dilation_radius) & (~tumor_mask)  # peri_mask就是生成的肿瘤周边区域

        # # 合并肿瘤和周围区域，计算bounding box
        # combined_mask = tumor_mask | peri_mask
        # nonzero_coords = np.array(np.nonzero(combined_mask))
        # minz, miny, minx = np.min(nonzero_coords, axis=1)
        # maxz, maxy, maxx = np.max(nonzero_coords, axis=1)

        # # 中心点  不裁剪也不用计算中心点
        # center = [(minz + maxz) // 2, (miny + maxy) // 2, (minx + maxx) // 2]

        # 计算裁剪区域起始坐标  不裁剪不用计算
        # crop_d, crop_h, crop_w = self.crop_size
        # start_z = max(0, center[0] - crop_d // 2)
        # start_y = max(0, center[1] - crop_h // 2)
        # start_x = max(0, center[2] - crop_w // 2)

        # 边界保护  不裁剪就不用边界保护
        # end_z = start_z + crop_d
        # end_y = start_y + crop_h
        # end_x = start_x + crop_w

        # max_z, max_y, max_x = ct_npy.shape
        # if end_z > max_z:
        #     start_z = max_z - crop_d
        #     end_z = max_z
        # if end_y > max_y:
        #     start_y = max_y - crop_h
        #     end_y = max_y
        # if end_x > max_x:
        #     start_x = max_x - crop_w

        # 裁剪图像与mask    改成不裁剪的就好
        # ct_crop = ct_npy[start_z:end_z, start_y:end_y, start_x:end_x]
        # pt_crop = pt_npy[start_z:end_z, start_y:end_y, start_x:end_x]
        # tumor_crop = tumor_mask[start_z:end_z, start_y:end_y, start_x:end_x]

        # 在裁剪后的区域重新生成peritumoral mask (避免越界错误)
        # peri_crop = binary_dilation(tumor_crop, iterations=dilation_radius) & (~tumor_crop)

        
        # 检查肿瘤周围区域是否为0
        # if np.sum(peri_mask) == 0:
        #     print(f'Warning: Empty peri-mask after cropping in sample {idx}')

        patient_name = ct_path.split('/')[-2]
        # 如果没有肿瘤，跳过
        if np.sum(tumor_mask) == 0:
            print(f'Patient: {patient_name} has no tumor.')

        # Apply masks to CT and PT

        ct_peri = ct_npy * peri_mask
        pt_peri = pt_npy * peri_mask

        peri_tensor = np.stack([ct_peri, pt_peri], axis=0).astype(np.float32)

        peri_tensor = torch.from_numpy(peri_tensor)
        event = torch.tensor(self.event[idx], dtype=torch.bool)
        pfs = torch.tensor(self.pfs[idx], dtype=torch.float32)

        
        return peri_tensor, event, pfs, patient_name


def evaluate_cindex(model, data_loader):
    model.eval()
    all_risks, all_events, all_pfs = [], [], []

    with torch.no_grad():
        for x, event, time, patient_name in data_loader:
            x = x.cuda()
            risk = model(x).squeeze().cpu().numpy()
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


def run_fold(fold, train_patients, val_patints, args, survival_file):
     print(f"\n===== Running Fold {fold} =====")

     train_ct_paths, train_pt_paths, train_gt_paths, train_event_list, train_pfs_list = build_data_lists(args.root_path, train_patients, survival_file)
     val_ct_paths, val_pt_paths, val_gt_paths, val_event_list, val_pfs_list = build_data_lists(args.root_path, val_patints, survival_file)

     train_dataset = SurvDataset(train_ct_paths, train_pt_paths, train_gt_paths, train_event_list, train_pfs_list)
     val_dataset = SurvDataset(val_ct_paths, val_pt_paths, val_gt_paths, val_event_list, val_pfs_list)
     
     train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)  
     val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=True)

     # === 训练Autoencoder阶段 ===
     autoencoder = Autoencoder3D(latent_dim=128).cuda()
     optimizer = torch.optim.Adam(autoencoder.parameters(), lr=1e-4)
     mse_loss = nn.MSELoss()
     cosine_loss = nn.CosineSimilarity(dim=1, eps=1e-6)
     best_val_loss = float('inf')

     for epoch in range(args.ae_epochs):
        autoencoder.train()
        for x, _, _, _ in train_loader:
            x = x.cuda()
            z_input = autoencoder.encoder(x)
            recon = autoencoder.decoder(z_input)
            z_recon = autoencoder.encoder(recon.detach())
            loss = mse_loss(recon, x) + 0.5 * (1 - cosine_loss(z_input, z_recon).mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 验证重建误差
        autoencoder.eval()
        val_loss = 0
        with torch.no_grad():
            for x, _, _, _ in val_loader:
                x = x.cuda()
                z_input = autoencoder.encoder(x)
                recon = autoencoder.decoder(z_input)
                z_recon = autoencoder.encoder(recon.detach())
                loss = mse_loss(recon, x) + 1.0 * (1 - cosine_loss(z_input, z_recon).mean())
                val_loss += loss.item()

        val_loss /= len(val_loader)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_encoder_state = autoencoder.encoder.state_dict()
            torch.save(best_encoder_state, os.path.join(args.ckpt, f'fold_{fold}_best_encoder.pth'))

     # === 微调 Cox 模型 ===
     encoder = Encoder3D(latent_dim=128).cuda()
     encoder.load_state_dict(best_encoder_state)
     for param in encoder.parameters():
        param.requires_grad = False

     model = CoxPredictor(encoder).cuda()
     optimizer = torch.optim.Adam(model.cox_layer.parameters(), lr=1e-4)
     criterion = CoxPHLoss()
     best_val_cindex = -1
     test_cindex = 0.0

     for epoch in range(args.cox_epochs):
        model.train()
        for x, event, time, _ in train_loader:
            x, event, time = x.cuda(), event.cuda(), time.cuda()
            risk = model(x)
            loss = criterion(risk, event, time)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_cindex = evaluate_cindex(model, val_loader)
        if val_cindex > best_val_cindex:
            best_val_cindex = val_cindex


        print(f"[Fold {fold} Epoch {epoch+1}] Val C-index: {val_cindex:.4f}")

     print(f"Best Validation C-index for Fold {fold}: {best_val_cindex:.4f}")
     return best_val_cindex


def main(args):

    survival_file = pd.read_csv(args.survival_path, index_col='PatientID')
    fold_file = pd.read_csv(args.fold_path)  # 包含PatientID和Fold列

    all_cindices = []

    for fold in range(5):
        train_patients = fold_file[fold_file['Fold'] != fold]['PatientID'].tolist()
        val_patients = fold_file[fold_file['Fold'] == fold]['PatientID'].tolist()
        cindex = run_fold(fold, train_patients, val_patients, args, survival_file)
        all_cindices.append(cindex)

    
    print(f'\n==== 5-Fold CV C-indx ====')
    for i, c in enumerate(all_cindices):
        print(f'Fold {i}: {c: .4f}')
    print(f'Mean C-index: {np.mean(all_cindices): .4f}') 
    

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='')
    parser = argparse.ArgumentParser(description='AE and CoxPH to prediction surival')
    parser.add_argument('--network', default='AE_CoxPH', help='Autoencoder and CoxPH')
    parser.add_argument('--root_path', default='/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_resampled96',
                        help='root directory of train and test data')
    parser.add_argument('--survival_path', default='/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_endpoint_training_final.csv',
                        help='survival file path')
    parser.add_argument('--ckpt', default='/mnt/wangjiao/paper3/hecktor2021_SurPre/Autoencoder/results_hecktor2022/sesmae_paths',
                        help='folder to output checkpoints')
    parser.add_argument('--fold_path', default='/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_patient_folds.csv',
                        help='5 fold cross validation')
    parser.add_argument('--ae_epochs', type=int, default=100, help='number of epochs to train autoencoder')
    parser.add_argument('--cox_epochs', type=int, default=50, help='number of epochs to train CoxPH')
    parser.add_argument('--batch_size', type=int, default=24, help='input batch size for training')
    parser.add_argument('--lr_rate', type=float, default=1e-4, help='learning rate')

    args = parser.parse_args()

    # test_patients = ['CHUM008', 'CHUM013', 'CHUM017', 'CHUM024', 'CHUM030', 'CHUM040', 'CHUM045', 'CHUM051', 'CHUM054', 
    #                  'CHUM062', 'CHUP002', 'CHUP008', 'CHUP020', 'CHUP022', 'CHUP038', 'CHUP044', 'CHUP059', 'CHUP064', 
    #                  'CHUP074', 'CHUS004', 'CHUS013', 'CHUS020', 'CHUS036', 'CHUS039', 'CHUS076', 'CHUV017', 'CHUV035', 
    #                  'CMDA028', 'CMDA038', 'CMDA058', 'CHUV048', 'CMDA017', 'CMDA024', 'CMDA072', 'CMDA079', 'CMDA092', 
    #                  'CMDA116', 'CMDA141', 'CMDA167', 'CMDA184', 'CMDA193', 'CHGJ007', 'CHGJ018', 'CHGJ081', 'CHGJ086', 
    #                  'CHGJ069', 'CHGJ050']

    
    main(args)



