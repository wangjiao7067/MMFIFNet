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


def main(args, test_patients):

    os.makedirs(args.ckpt, exist_ok=True)
    log_path = os.path.join(args.ckpt, 'unet_train_log_88.csv')

    patients = os.listdir(args.root_path)
    all_train_patients = list(set(patients) - set(test_patients))
    print('train patients num:', len(all_train_patients))

    # Split train into train + valid
    train_patients, valid_patients = train_test_split(all_train_patients, test_size=0.1, random_state=42)
    print('Train:', len(train_patients), '| Valid:', len(valid_patients))


    train_dataset = HecktorSliceDataset(args.root_path, train_patients)
    valid_dataset = HecktorSliceDataset(args.root_path, valid_patients)
    test_dataset = HecktorSliceDataset(args.root_path, test_patients)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # 训练UNet
    dice_loss = DiceLoss(n_classes=2)
    ce_loss = CrossEntropyLoss()
    unet = UNet(in_channels=2, out_channels=2).cuda()
    optimizer = torch.optim.Adam(unet.parameters(), lr=1e-4)


    best_val_dice = 0.0
    
    for epoch in range(args.unet_epochs):
        unet.train()
        train_epoch_loss = 0.0
        train_count = 0 
        for image, mask, patient, index in train_loader:
            image, mask = image.cuda(), mask.cuda()
            feature, segmentation = unet(image)

            loss_dice = dice_loss(segmentation, mask, softmax=True)
            loss_ce = ce_loss(segmentation, mask[:].long())
            loss = 0.4 * loss_ce + 0.6 * loss_dice

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_epoch_loss += loss.item()
            train_count += 1

        # 添加验证部分
        unet.eval()
        val_loss = 0.0
        val_dice = 0.0
        val_hd95 = 0.0
        with torch.no_grad():
            val_count = 0
            for image, mask, patient, index in valid_loader:
                image, mask = image.cuda(), mask.cuda()
                feature, segmentation = unet(image)

                val_loss_dice = dice_loss(segmentation, mask, softmax=True)
                val_loss_ce = ce_loss(segmentation, mask[:].long())
                loss = 0.4 * val_loss_ce + 0.6 * val_loss_dice

                val_loss += loss.item()

                prediction = torch.argmax(torch.softmax(segmentation, dim=1), dim=1).squeeze(0)
                prediction = prediction.cpu().detach().numpy()
                mask = mask.squeeze(0).cpu().detach().numpy()
                dice, hd95 = calculate_metric_percase(prediction==1, mask==1)

                val_dice += dice
                val_hd95 += hd95
                val_count += 1
        
        avg_train_loss = train_epoch_loss / train_count
        avg_val_loss = val_loss / val_count
        avg_val_dice = val_dice / val_count
        avg_val_hd95 = val_hd95 / val_count
        print(f'[UNet Epoch {epoch+1}/{args.unet_epochs} | Train Loss:{avg_train_loss:.4f} | Valid Loss:{avg_val_loss:.4f} | Valid Dice:{avg_val_dice:.4f} | Valid HD95:{avg_val_hd95:.4f}]')
        save_log(log_path, ['UNet', epoch+1, avg_train_loss, avg_val_loss, avg_val_dice, avg_val_hd95], 
                 header=['Stage', 'Epoch', 'TrainLoss', 'ValidLoss', 'ValidDice', 'ValidHD95'])
        

        # 保存unet模型参数
        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            best_unet_state = unet.state_dict()
            torch.save(best_unet_state, os.path.join(args.ckpt, 'best_unet_96_88.pth'))
    
    # 报错最后一轮unet模型
    torch.save(unet.state_dict(), os.path.join(args.ckpt, 'final_unet_96_88.pth'))

    unet_test = UNet(in_channels=2, out_channels=2).cuda()
    unet_test.load_state_dict(torch.load(os.path.join(args.ckpt, 'best_unet_96_88.pth')))
    for param in unet_test.parameters():
        param.require_grad = False
    unet_test.eval()
    test_dice = 0.0
    test_hd95 = 0.0
    with torch.no_grad():
        test_count = 0
        for image, mask, patient, index in test_loader:
            image, mask = image.cuda(), mask.cuda()
            feature, segmentation = unet_test(image)

            prediction = torch.argmax(torch.softmax(segmentation, dim=1), dim=1).squeeze(0)
            prediction = prediction.cpu().detach().numpy()
            mask = mask.squeeze(0).cpu().detach().numpy()
            dice, hd95 = calculate_metric_percase(prediction==1, mask==1)

            test_dice += dice
            test_hd95 += hd95
            test_count += 1
    avg_test_dice = test_dice / test_count
    avg_test_hd95 = test_hd95 / test_count
    print(f'avg_test_dice: {avg_test_dice:.4f} | avg_test_hd95:{avg_test_hd95:.4f}')


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='')
    parser = argparse.ArgumentParser(description='UNet and CoxPH to prediction surival')
    parser.add_argument('--network', default='UNet_CoxPH', help='UNet and CoxPH')
    parser.add_argument('--root_path', default='/mnt/wangjiao/paper3/data/hecktor2021/hecktor2021_resampled96_slices',
                        help='root directory of train and test data')
    parser.add_argument('--survival_path', default='/mnt/wangjiao/paper3/data/hecktor2021_patient_endpoint_training.csv',
                        help='survival file path')
    parser.add_argument('--ckpt', default='/mnt/wangjiao/paper3/hecktor2021_SurPre/UNet/results',
                        help='folder to output checkpoints')
    parser.add_argument('--unet_epochs', type=int, default=300, help='number of epochs to train unet')
    parser.add_argument('--cox_epochs', type=int, default=50, help='number of epochs to train CoxPH')
    parser.add_argument('--batch_size', type=int, default=12, help='input batch size for training')
    parser.add_argument('--lr_rate', type=float, default=1e-4, help='learning rate')

    args = parser.parse_args()

    test_patients = ['CHGJ007', 'CHGJ015', 'CHGJ034', 'CHGJ055', 'CHMR013', 'CHUM007', 'CHUM021',
                 'CHUM042', 'CHUM043', 'CHUM044', 'CHUM049', 'CHUM056', 'CHUM065', 'CHUP006',
                 'CHUP015', 'CHUP021', 'CHUS007', 'CHUS021', 'CHUS031', 'CHUS039', 'CHUS046',
                 'CHUS057', 'CHUS064', 'CHUS097']
    
    main(args, test_patients)