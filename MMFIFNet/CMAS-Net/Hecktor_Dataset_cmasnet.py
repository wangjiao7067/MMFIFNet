import os
import torch
import numpy as np
import SimpleITK as sitk
from torch.utils.data import Dataset, DataLoader




# ==== 3. 数据集示例 ====
class HecktorDataset(Dataset):
    def __init__(self, ct_paths, pt_paths, gt_paths, event_list, pfs_list, clinical_df):
        super(HecktorDataset, self).__init__()
        self.ct_paths = ct_paths
        self.pt_paths = pt_paths
        self.gt_paths = gt_paths

        self.event = event_list
        self.pfs = pfs_list

        self.clinical_df = clinical_df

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
        gt_npy = sitk.GetArrayFromImage(gt_itk).astype(np.float32)
        
        ct_tensor = torch.from_numpy(ct_npy)
        pt_tensor = torch.from_numpy(pt_npy)
        gt_tensor = torch.from_numpy(gt_npy)

        ct_tensor = torch.unsqueeze(ct_tensor, dim=0)
        pt_tensor = torch.unsqueeze(pt_tensor, dim=0)
        ct_pt_tensor = torch.cat((ct_tensor, pt_tensor), dim=0)

        event = torch.tensor(self.event[idx], dtype=torch.bool)
        pfs = torch.tensor(self.pfs[idx], dtype=torch.float32)

        patient_name = ct_path.split('/')[-2]

        cli_feat = self.clinical_df.loc[patient_name].values.astype(np.float32)

        return ct_pt_tensor, gt_tensor, cli_feat, event, pfs, patient_name
