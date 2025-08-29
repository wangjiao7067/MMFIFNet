import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from einops import rearrange
from torch import einsum


class FastSmoothSENorm(nn.Module):
    class SEWeights(nn.Module):
        def __init__(self, in_channels, reduction=2):
            super().__init__()
            self.conv1 = nn.Conv3d(in_channels, in_channels // reduction, kernel_size=1, stride=1, padding=0, bias=True)
            self.conv2 = nn.Conv3d(in_channels // reduction, in_channels, kernel_size=1, stride=1, padding=0, bias=True)

        def forward(self, x):
            b, c, d, h, w = x.size()
            # GAP操作,不是nn.AdaptiveAvgPool
            # 正常的Norm操作也是b,c,-1（h*w或者d*h*w作为一个维度）
            out = torch.mean(x.view(b, c, -1), dim=-1).view(b, c, 1, 1, 1)  # output_shape: in_channels x (1, 1, 1)
            out = F.relu(self.conv1(out))
            out = self.conv2(out)
            return out

    def __init__(self, in_channels, reduction=2):
        super(FastSmoothSENorm, self).__init__()
        self.norm = nn.InstanceNorm3d(in_channels, affine=False)
        self.gamma = self.SEWeights(in_channels, reduction)
        self.beta = self.SEWeights(in_channels, reduction)

    def forward(self, x):
        gamma = torch.sigmoid(self.gamma(x))
        beta = torch.tanh(self.beta(x))
        x = self.norm(x)
        return gamma * x + beta
    

class CliNorm(nn.Module):
    class CliWeights(nn.Module):
        def __init__(self, in_channels, cli_channels, reduction=2):
            super().__init__()
            self.linear1 = nn.Linear(cli_channels, in_channels)
            self.conv1 = nn.Conv3d(in_channels, in_channels // reduction, kernel_size=1, stride=1, padding=0, bias=True)
            self.conv2 = nn.Conv3d(in_channels // reduction, in_channels, kernel_size=1, stride=1, padding=0, bias=True)
            self.linear2 = nn.Linear(2*in_channels, in_channels)

        def forward(self, x, cli):
            b, c, d, h, w = x.size()
            cli_proj = self.linear1(cli)  # [B, cli_c]
            x_gap = torch.mean(x.view(b, c, -1), dim=-1)  # [b, c]
            x_cli = torch.cat([x_gap, cli_proj], dim=1)
            x_cli = self.linear2(x_cli).view(b, c, 1, 1, 1)
            x_cli = F.relu(self.conv1(x_cli))
            x_cli = self.conv2(x_cli)
            return x_cli
    
    def __init__(self, in_channels, cli_channels, reduction=2):
        super(CliNorm, self).__init__()
        self.norm = nn.InstanceNorm3d(in_channels, affine=False)
        self.gamma = self.CliWeights(in_channels, cli_channels, reduction)
        self.beta = self.CliWeights(in_channels, cli_channels, reduction)

    def forward(self, x, cli):
        gamma = torch.sigmoid(self.gamma(x, cli))
        beta = torch.tanh(self.beta(x, cli))
        x = self.norm(x)
        return gamma * x + beta

    
class SEpool(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.pool1 = nn.MaxPool3d(2)
        self.pool2 = nn.AvgPool3d(2)
        self.se_norm = FastSmoothSENorm(in_channels*2)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv3d(in_channels*2, in_channels, kernel_size=3, padding=1)



    def forward(self, x):
        x1 = self.pool1(x)
        x2 = self.pool2(x)
        x = torch.cat([x2, x1], dim=1)
        x = self.se_norm(x)
        x = self.relu(x)
        x = self.conv(x)

        return x
    

class Downsample_block(nn.Module):  # 2， 8， 16， 8， 8， 0
    def __init__(self, in_channels, out_channels, cli_channels):
        super(Downsample_block, self).__init__()
        #卷积，激励，正则，卷积，激励，正则，最大池化
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.senorm1 = FastSmoothSENorm(out_channels)

        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.senorm2 = FastSmoothSENorm(out_channels)

        self.conv3 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.clinorm = CliNorm(out_channels, cli_channels)

        self.conv4 = nn.Conv3d(2*out_channels, out_channels, 3, padding=1)
        self.se_pool = SEpool(out_channels)
    def forward(self, x, cli):
        x = F.relu(self.senorm1(self.conv1(x)))
        y = F.relu((self.senorm2(self.conv2(x))))  # out_channels
        x_cli = F.relu((self.clinorm(self.conv3(x), cli)))  # out_channels

        y_x_cli = torch.cat([y, x_cli], dim=1)
        y_x_cli = self.conv4(y_x_cli)

        pool_out = self.se_pool(y_x_cli)
        return pool_out, y_x_cli, x_cli, y  # 传向下一层编码器， 跳跃连接，临床特征，影像特征


class Upsample_block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Upsample_block, self).__init__()
        #逆卷积，合并，卷积，正则化，激励，卷积，正则化，激励
        self.transconv = nn.ConvTranspose3d(in_channels, out_channels, 4, padding=1, stride=2)
        self.conv1 = nn.Conv3d(in_channels+out_channels, out_channels, 3, padding=1)
        self.senorm1 = FastSmoothSENorm(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.senorm2 = FastSmoothSENorm(out_channels)

    def forward(self, x, y):
        x = self.transconv(x)  # 64,32, 16, 8
        # print(f'x shape:{x.shape} | y shape:{y.shape}')
        x_temp = torch.cat((x, y), dim=1)  #192+64=256, 96+32=128, 48+16=64, 
        x = F.relu(self.senorm1(self.conv1(x_temp)))  # 512->64, 256->32, 128->16
#         x = F.relu(self.senorm2(self.conv2(x)))
        return x


class CMASNet(nn.Module):
    def __init__(self, ):
        in_chan = 2
        out_chan = 2
        super(CMASNet, self).__init__()
        # HECKTOR2021的临床特征长度是28
        # HECKTOR2022的临床特征长度是4
        # HN1的临床特征长度是14
        self.down1 = Downsample_block(in_chan, 16, 14)
        self.down2 = Downsample_block(16, 32, 14)
        self.down3 = Downsample_block(32, 64, 14)
        self.down4 = Downsample_block(64, 128, 14)
        self.conv1 = nn.Conv3d(128, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm3d(16)
        self.conv2 = nn.Conv3d(16, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm3d(128)
        
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        
        self.up4 = Upsample_block(128, 64)
        self.up3 = Upsample_block(64, 32)
        self.up2 = Upsample_block(32, 16)
        self.up1 = Upsample_block(16, 8)
        
        self.conv_out = nn.Conv3d(8, out_chan, 3, padding=1)

    def forward(self, x, cli_tensor):

        # print(f'cli_tensor shape: {cli_tensor.shape}')  # 好像是28

        B, C, _, _, _ = x.size()

        x, x_skip1, x_cli1, x_se1 = self.down1(x, cli_tensor)  # 传向下一编码器， 跳跃连接，临床特征，影像特征
        # 需要映射为特征的只有x_cli和x_se

        # 映射
        x_cli1_ = []
        for i in range(x_cli1.shape[1]):
            x_cli1_c = self.global_avg_pool(x_cli1[:, i, :, :, :])
            x_cli1_.append(x_cli1_c)
        x_cli1_ = torch.cat(x_cli1_, dim=1)
        x_cli1_ = x_cli1_.view(B, -1)

        x_se1_ = []
        for i in range(x_se1.shape[1]):
            x_se1_c = self.global_avg_pool(x_se1[:, i, :, :, :])
            x_se1_.append(x_se1_c)
        x_se1_ = torch.cat(x_se1_, dim=1)
        x_se1_ = x_se1_.view(B, -1)

        
        x, x_skip2, x_cli2, x_se2 = self.down2(x, cli_tensor)  # x是分辨率降低的，y是未降低分辨率的

        # 映射
        x_cli2_ = []
        for i in range(x_cli2.shape[1]):
            x_cli2_c = self.global_avg_pool(x_cli2[:, i, :, :, :])
            x_cli2_.append(x_cli2_c)
        x_cli2_ = torch.cat(x_cli2_, dim=1)
        x_cli2_ = x_cli2_.view(B, -1)

        x_se2_ = []
        for i in range(x_se2.shape[1]):
            x_se2_c = self.global_avg_pool(x_se2[:, i, :, :, :])
            x_se2_.append(x_se2_c)
        x_se2_ = torch.cat(x_se2_, dim=1)
        x_se2_ = x_se2_.view(B, -1)


        x, x_skip3, x_cli3, x_se3 = self.down3(x, cli_tensor)

        # 映射
        x_cli3_ = []
        for i in range(x_cli3.shape[1]):
            x_cli3_c = self.global_avg_pool(x_cli3[:, i, :, :, :])
            x_cli3_.append(x_cli3_c)
        x_cli3_ = torch.cat(x_cli3_, dim=1)
        x_cli3_ = x_cli3_.view(B, -1)

        x_se3_ = []
        for i in range(x_se3.shape[1]):
            x_se3_c = self.global_avg_pool(x_se3[:, i, :, :, :])
            x_se3_.append(x_se3_c)
        x_se3_ = torch.cat(x_se3_, dim=1)
        x_se3_ = x_se3_.view(B, -1)

        x, x_skip4, x_cli4, x_se4 = self.down4(x, cli_tensor)

        # 映射
        x_cli4_ = []
        for i in range(x_cli4.shape[1]):
            x_cli4_c = self.global_avg_pool(x_cli4[:, i, :, :, :])
            x_cli4_.append(x_cli4_c)
        x_cli4_ = torch.cat(x_cli4_, dim=1)
        x_cli4_ = x_cli4_.view(B, -1)

        x_se4_ = []
        for i in range(x_se4.shape[1]):
            x_se4_c = self.global_avg_pool(x_se4[:, i, :, :, :])
            x_se4_.append(x_se4_c)
        x_se4_ = torch.cat(x_se4_, dim=1)
        x_se4_ = x_se4_.view(B, -1)
        
        x = F.dropout3d(F.relu(self.bn1(self.conv1(x))))

        # 映射
        x_bottle_ = []
        for i in range(x.shape[1]):
            x_bottle_c = self.global_avg_pool(x[:, i, :, :, :])
            x_bottle_.append(x_bottle_c)
        x_bottle_ = torch.cat(x_bottle_, dim=1)
        x_bottle_ = x_bottle_.view(B, -1)

        x = F.dropout3d(F.relu(self.bn2(self.conv2(x))))

        x = self.up4(x, x_skip4)
        x = self.up3(x, x_skip3)
        x = self.up2(x, x_skip2)
        x = self.up1(x, x_skip1)

        x_out = torch.cat([x_cli1_, x_cli2_, x_cli3_, x_cli4_, x_se1_, x_se2_, x_se3_, x_se4_, x_bottle_], dim=1)
        x_out = x_out.to(torch.float32)
#
        # print(f'x_out shape: {x_out.shape}')  # [4, 496]
        x_segmentation = self.conv_out(x)


        return x_out, x_segmentation


