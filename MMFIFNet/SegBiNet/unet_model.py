import torch
import torch.nn as nn
import torch.nn.functional as F

class Downsample_block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Downsample_block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
    
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        y = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(y, kernel_size=2, stride=2)
        return x, y
    

class Upsample_block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Upsample_block, self).__init__()
        self.transconv = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv1 = nn.Conv2d(in_channels+out_channels, out_channels, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x, y):
        x = self.transconv(x)
        x_temp = torch.cat([x, y], dim=1)
        x = F.relu(self.bn1(self.conv1(x_temp)))
        x = F.relu(self.bn2(self.conv2(x)))
        return x



class UNet(nn.Module):
    def __init__(self, in_channels, out_channels=2):
        super(UNet, self).__init__()

        self.down1 = Downsample_block(in_channels, 16)
        self.down2 = Downsample_block(16, 32)
        self.down3 = Downsample_block(32, 64)
        self.down4 = Downsample_block(64, 128)

        self.conv1 = nn.Conv2d(128, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.up4 = Upsample_block(128, 64)
        self.up3 = Upsample_block(64, 32)
        self.up2 = Upsample_block(32, 16)
        self.up1 = Upsample_block(16, 8)

        self.conv_out = nn.Conv2d(8, out_channels, 3, 1, 1)

    def forward(self, x):
        batch_size = x.shape[0]

        x, y1 = self.down1(x)  # x是降低分辨率的，y1是未降低分辨率的x
        x_down1 = []
        for i in range(x.shape[1]):
            x_down = self.gap(x[:, i, :, :])
            x_down1.append(x_down)
        x_down1 = torch.cat(x_down1, dim=1)
        x_down1 = x_down1.view(batch_size, -1)

        x, y2 = self.down2(x)
        x_down2 = []
        for i in range(x.shape[1]):
            x_down = self.gap(x[:, i, :, :])
            x_down2.append(x_down)
        x_down2 = torch.cat(x_down2, dim=1)
        x_down2 = x_down2.view(batch_size, -1)

        x, y3 = self.down3(x)
        x_down3 = []
        for i in range(x.shape[1]):
            x_down = self.gap(x[:, i, :, :])
            x_down3.append(x_down)
        x_down3 = torch.cat(x_down3, dim=1)
        x_down3 = x_down3.view(batch_size, -1)

        x, y4 = self.down4(x)
        x_down4 = []
        for i in range(x.shape[1]):
            x_down = self.gap(x[:, i, :, :])
            x_down4.append(x_down)
        x_down4 = torch.cat(x_down4, dim=1)
        x_down4 = x_down4.view(batch_size, -1)

        x = F.dropout2d(F.relu(self.bn1(self.conv1(x))))

        x_bottle = []
        for i in range(x.shape[1]):
            x_ = self.gap(x[:, i, :, :])
            x_bottle.append(x_)
        x_bottle = torch.cat(x_bottle, dim=1)
        x_bottle = x_bottle.view(batch_size, -1)

        x = F.dropout2d(F.relu(self.bn2(self.conv2(x))))

        x = self.up4(x, y4)
        # x_up4 = []
        # for i in range(x.shape[1]):
        #     x_up = self.gap(x[:, i, :, :])
        #     x_up4.append(x_up)
        # x_up4 = torch.cat(x_up4, dim=1)
        # x_up4 = x_up4.view(batch_size, -1)

        x = self.up3(x, y3)
        # x_up3 = []
        # for i in range(x.shape[1]):
        #     x_up = self.gap(x[:, i, :, :])
        #     x_up3.append(x_up)
        # x_up3 = torch.cat(x_up3, dim=1)
        # x_up3 = x_up3.view(batch_size, -1)

        x = self.up2(x, y2)
        x_up2 = []
        for i in range(x.shape[1]):
            x_up = self.gap(x[:, i, :, :])
            x_up2.append(x_up)
        x_up2 = torch.cat(x_up2, dim=1)
        x_up2 = x_up2.view(batch_size, -1)

        x = self.up1(x, y1)
        x_up1 = []
        for i in range(x.shape[1]):
            x_up = self.gap(x[:, i, :, :])
            x_up1.append(x_up)
        x_up1 = torch.cat(x_up1, dim=1)
        x_up1 = x_up1.view(batch_size, -1)


        # x_out = torch.cat([x_down1, x_down2, x_bottle, x_up1, x_up2], dim=1)  # 16+32+16+16+8=88
        # 之前返回的是[x_down1, x_down2, x_up2, x_up1], 16+32+16+8=72
        x_out = torch.cat([x_down1, x_down2, x_down3, x_down4, x_bottle], dim=1)  #  16+32+64+128+16=256
        # [x_down1, x_down2, x_down3, x_down4, x_bottle, x_up1, x_up2, x_up3, x_up4]   16+32+64+128+16+64+32+16+8=376
        x_out = x_out.to(torch.float32)

        x_segmentation = self.conv_out(x)

        return x_out, x_segmentation