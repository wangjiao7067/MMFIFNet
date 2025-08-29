import os
import csv
import torch
import argparse
import numpy as np
import pandas as pd
from PIL import Image
import torch.nn as nn
import SimpleITK as sitk
from thop import profile
import matplotlib.pyplot as plt
import torch.nn.functional as F
from scipy.ndimage import binary_dilation
from ptflops import get_model_complexity_info
from lifelines.utils import concordance_index
from torch.utils.data import Dataset, DataLoader
from torch.nn.modules.loss import CrossEntropyLoss
from sklearn.model_selection import train_test_split
from medpy import metric
import torchvision.transforms as T

    

from unet_model import UNet
from slicedataset import HecktorSliceDataset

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
    

def save_log(log_path, log_data, header=None):
    write_header = not os.path.exists(log_path)
    with open(log_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header and header:
            writer.writerow(header)
        writer.writerow(log_data)


def main(args):

    folds_df = pd.read_csv(args.folds)

    for current_fold in range(5):
        print(f'========= Fold {current_fold} =========')
        os.makedirs(args.ckpt, exist_ok=True)
        log_path = os.path.join(args.ckpt, f'unet_train_log_fold{current_fold}.csv')

        # 获取当前fold的划分
        train_patients = folds_df[folds_df['Fold'] != current_fold]['PatientID'].tolist()
        test_patients = folds_df[folds_df['Fold'] == current_fold]['PatientID'].tolist()

        train_dataset = HecktorSliceDataset(args.root_path, train_patients)
        test_dataset = HecktorSliceDataset(args.root_path, test_patients)

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

        # 初始化模型
        dice_loss = DiceLoss(n_classes=2)
        ce_loss = CrossEntropyLoss()
        unet = UNet(in_channels=2, out_channels=2).cuda()
        optimizer = torch.optim.Adam(unet.parameters(), lr=1e-4)


        best_val_dice = 0.0
        best_val_hd95 = None

        for epoch in range(args.unet_epochs):
            unet.train()
            total_loss = 0.0
            for image, mask, _, _ in train_loader:
                image, mask = image.cuda(), mask.cuda()
                feature, segmentation = unet(image)

                loss_dice = dice_loss(segmentation, mask, softmax=True)
                loss_ce = ce_loss(segmentation, mask.long())
                loss = 0.4 * loss_ce + 0.6 * loss_dice

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            # 评估
            unet.eval()
            val_dice = 0.0
            val_hd95 = 0.0
            with torch.no_grad():
                for image, mask, _, _ in test_loader:
                    image, mask = image.cuda(), mask.cuda()
                    _, segmentation = unet(image)
                    pred = torch.argmax(torch.softmax(segmentation, dim=1), dim=1).squeeze(0)
                    pred = pred.cpu().detach().numpy()
                    mask = mask.squeeze(0).cpu().detach().numpy()
                    dice, hd95 = calculate_metric_percase(pred == 1, mask == 1)
                    val_dice += dice
                    val_hd95 += hd95

            avg_val_dice = val_dice / len(test_loader)
            avg_val_hd95 = val_hd95 / len(test_loader)
            print(f'[Fold {current_fold} | Epoch {epoch+1}/{args.unet_epochs} | Val Dice: {avg_val_dice:.4f} | Val HD95: {avg_val_hd95:.4f}]')
            save_log(log_path, ['UNet', current_fold, epoch+1, avg_val_dice, avg_val_hd95], 
                     header=['Stage', 'Fold', 'Epoch', 'ValidDice', 'ValidHD95'])
            
            if avg_val_dice > best_val_dice:
                best_val_dice = avg_val_dice
                best_val_hd95 = avg_val_hd95
                best_state = unet.state_dict()
                torch.save(best_state, os.path.join(args.ckpt, f'best_unet_fold{current_fold}.pth'))

        print(f'best_val_dice: {best_val_dice}, best_val_hd95: {best_val_hd95}')

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='')
    parser = argparse.ArgumentParser(description='UNet and CoxPH to prediction surival')
    parser.add_argument('--network', default='UNet_CoxPH', help='UNet and CoxPH')
    parser.add_argument('--root_path', default='/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_resampled96_slices',
                        help='root directory of train and test data')
    parser.add_argument('--survival_path', default='/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_endpoint_training.csv',
                        help='survival file path')
    parser.add_argument('--ckpt', default='/mnt/wangjiao/paper3/hecktor2021_SurPre/UNet/results_hecktor2022',
                        help='folder to output checkpoints')
    parser.add_argument('--folds', default='/mnt/wangjiao/paper3/data/hecktor2022/hecktor2022_patient_folds.csv',
                        help='split 5 folds')
    parser.add_argument('--unet_epochs', type=int, default=300, help='number of epochs to train unet')
    parser.add_argument('--cox_epochs', type=int, default=50, help='number of epochs to train CoxPH')
    parser.add_argument('--batch_size', type=int, default=12, help='input batch size for training')
    parser.add_argument('--lr_rate', type=float, default=1e-4, help='learning rate')

    args = parser.parse_args()

    
    main(args)