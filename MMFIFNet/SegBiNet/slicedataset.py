import os
import re
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T



class HecktorSliceDataset(Dataset):
    def __init__(self, root_dir, patients_list, mode='train', transform=None):
        self.root_dir = root_dir  # args.root_path
        self.patients_list = patients_list
        self.transform = transform if transform else T.ToTensor()

        self.data = []  # list of (ct_path, pt_path, mask_path)

        for patient in patients_list:
            patient_dir = os.path.join(root_dir, patient)
            ct_slices = sorted([f for f in os.listdir(patient_dir) if f.startswith('ct_')])
            for ct_slice in ct_slices:
                ct_path = os.path.join(patient_dir, ct_slice)
                pt_path = os.path.join(patient_dir, ct_slice.replace('ct', 'pt'))
                gt_path = os.path.join(patient_dir, ct_slice.replace('ct', 'gt'))
                self.data.append((ct_path, pt_path, gt_path))
            

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        ct_path, pt_path, gt_path = self.data[idx]
        patient = ct_path.split('/')[-2]

        file_name = ct_path.split('/')[-1]
        match = re.search(r'ct_(\d+)', file_name)
        index = match.group(1) if match else None

        ct = np.asarray(Image.open(ct_path).convert('L'))
        pt = np.asarray(Image.open(pt_path).convert('L'))
        gt = np.asarray(Image.open(gt_path).convert('L')) / 255

        # ct和pt通道拼接
        image = np.stack([ct, pt], axis=0)

        image = torch.from_numpy(image).float() 
        mask = torch.from_numpy(gt).float()

        return image, mask, patient, index
