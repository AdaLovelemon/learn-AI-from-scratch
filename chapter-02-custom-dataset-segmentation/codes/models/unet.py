import torch
import torch.nn as nn


def make_norm(num_channels, norm_type='bn', gn_groups=8):
    if norm_type == 'bn':
        return nn.BatchNorm2d(num_channels)
    if norm_type == 'gn':
        groups = min(gn_groups, num_channels)
        while num_channels % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, num_channels)
    raise ValueError(f'Unsupported norm_type: {norm_type}')

class DoubleConv(nn.Module):
    """两次卷积 + Norm + ReLU"""
    def __init__(self, in_ch, out_ch, norm_type='bn', gn_groups=8):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            make_norm(out_ch, norm_type=norm_type, gn_groups=gn_groups),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            make_norm(out_ch, norm_type=norm_type, gn_groups=gn_groups),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_classes=2, base_filters=64, norm_type='bn', gn_groups=8):
        super(UNet, self).__init__()
        
        # --- 编码器 (Encoder) ---
        self.enc1 = DoubleConv(3, base_filters, norm_type=norm_type, gn_groups=gn_groups)      # 3 -> 64
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = DoubleConv(base_filters, base_filters * 2, norm_type=norm_type, gn_groups=gn_groups) # 64 -> 128
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = DoubleConv(base_filters * 2, base_filters * 4, norm_type=norm_type, gn_groups=gn_groups) # 128 -> 256
        self.pool3 = nn.MaxPool2d(2)
        
        self.enc4 = DoubleConv(base_filters * 4, base_filters * 8, norm_type=norm_type, gn_groups=gn_groups) # 256 -> 512
        self.pool4 = nn.MaxPool2d(2)
        
        # --- 瓶颈层 (Bottleneck) ---
        self.bottleneck = DoubleConv(base_filters * 8, base_filters * 16, norm_type=norm_type, gn_groups=gn_groups)
        
        # --- 解码器 (Decoder) ---
        self.upconv4 = nn.ConvTranspose2d(base_filters * 16, base_filters * 8, 2, stride=2)
        self.dec4 = DoubleConv(base_filters * 16, base_filters * 8, norm_type=norm_type, gn_groups=gn_groups) # 注意：这里通道数是 8+8=16
        
        self.upconv3 = nn.ConvTranspose2d(base_filters * 8, base_filters * 4, 2, stride=2)
        self.dec3 = DoubleConv(base_filters * 8, base_filters * 4, norm_type=norm_type, gn_groups=gn_groups)
        
        self.upconv2 = nn.ConvTranspose2d(base_filters * 4, base_filters * 2, 2, stride=2)
        self.dec2 = DoubleConv(base_filters * 4, base_filters * 2, norm_type=norm_type, gn_groups=gn_groups)
        
        self.upconv1 = nn.ConvTranspose2d(base_filters * 2, base_filters, 2, stride=2)
        self.dec1 = DoubleConv(base_filters * 2, base_filters, norm_type=norm_type, gn_groups=gn_groups)
        
        self.out = nn.Conv2d(base_filters, n_classes, 1)

    def forward(self, x):
        # 编码器前向
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        
        # 瓶颈
        b = self.bottleneck(self.pool4(e4))
        
        # 解码器前向 (包含跳跃连接)
        d4 = self.upconv4(b)
        # 拼接：上采样后的特征 + 对应的编码器特征
        d4 = torch.cat((e4, d4), dim=1) 
        d4 = self.dec4(d4)
        
        d3 = self.upconv3(d4)
        d3 = torch.cat((e3, d3), dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.upconv2(d3)
        d2 = torch.cat((e2, d2), dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.upconv1(d2)
        d1 = torch.cat((e1, d1), dim=1)
        d1 = self.dec1(d1)
        
        return self.out(d1)