"""
U-Net模型实现。
用于图像分割任务，支持Pascal VOC等数据集。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """U-Net中的双卷积块（卷积+BN+ReLU重复两次）"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super(DoubleConv, self).__init__()
        if not mid_channels:
            mid_channels = out_channels

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """U-Net分割模型，支持Pascal VOC（21类别）"""

    def __init__(self, in_channels=3, num_classes=21, features=[64, 128, 256, 512]):
        """
        参数:
            in_channels: 输入通道数（RGB图像为3）
            num_classes: 输出类别数（VOC为21，包括背景）
            features: 各层特征通道数列表
        """
        super(UNet, self).__init__()

        # 编码器（下采样）路径
        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        for feature in features:
            self.encoder.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # 瓶颈层
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # 解码器（上采样）路径
        self.decoder = nn.ModuleList()
        self.upconvs = nn.ModuleList()

        # 反转特征列表用于解码器
        features_rev = list(reversed(features))

        for i in range(len(features_rev)):
            # 上采样层
            self.upconvs.append(
                nn.ConvTranspose2d(
                    features_rev[i] * 2 if i == 0 else features_rev[i-1],
                    features_rev[i],
                    kernel_size=2,
                    stride=2
                )
            )
            # 解码器块（包含跳跃连接）
            self.decoder.append(
                DoubleConv(
                    features_rev[i] * 2,  # 跳跃连接：上采样特征 + 编码器特征
                    features_rev[i]
                )
            )

        # 输出层
        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x):
        # 保存编码器特征用于跳跃连接
        encoder_features = []

        # 编码器路径
        for encoder_block in self.encoder:
            x = encoder_block(x)
            encoder_features.append(x)
            x = self.pool(x)

        # 瓶颈层
        x = self.bottleneck(x)

        # 解码器路径（反向遍历）
        encoder_features_rev = list(reversed(encoder_features))

        for i, (upconv, decoder_block) in enumerate(zip(self.upconvs, self.decoder)):
            # 上采样
            x = upconv(x)

            # 跳跃连接（拼接编码器特征）
            encoder_feature = encoder_features_rev[i]

            # 调整大小（如果尺寸不匹配）
            if x.shape != encoder_feature.shape:
                x = F.interpolate(x, size=encoder_feature.shape[2:], mode='bilinear', align_corners=True)

            # 拼接特征
            x = torch.cat([encoder_feature, x], dim=1)

            # 解码器块
            x = decoder_block(x)

        # 输出层
        output = self.final_conv(x)

        return output


class SimpleUNet(nn.Module):
    """简化版U-Net，用于教学演示"""

    def __init__(self, in_channels=3, num_classes=21):
        super(SimpleUNet, self).__init__()

        # 编码器
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)

        self.pool = nn.MaxPool2d(2)

        # 瓶颈层
        self.bottleneck = DoubleConv(512, 1024)

        # 解码器
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(1024, 512)  # 1024 = 512(上采样) + 512(跳跃连接)

        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512, 256)

        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128)

        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        # 输出层
        self.out_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        # 编码器
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))

        # 瓶颈
        bottleneck = self.bottleneck(self.pool(enc4))

        # 解码器（带跳跃连接）
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat([dec4, enc4], dim=1)
        dec4 = self.dec4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.dec3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1)

        # 输出
        output = self.out_conv(dec1)

        return output


def create_unet(in_channels=3, num_classes=21, simple=False):
    """创建U-Net模型"""
    if simple:
        return SimpleUNet(in_channels=in_channels, num_classes=num_classes)
    else:
        return UNet(in_channels=in_channels, num_classes=num_classes)


def test_unet():
    """测试U-Net模型"""
    print("=" * 60)
    print("测试U-Net模型")
    print("=" * 60)

    # 测试完整版U-Net
    model = create_unet(in_channels=3, num_classes=21, simple=False)

    print(f"模型类型: U-Net (完整版)")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 测试前向传播
    test_input = torch.randn(2, 3, 256, 256)  # batch_size=2, 256x256图像
    output = model(test_input)

    print(f"输入形状: {test_input.shape}")
    print(f"输出形状: {output.shape}")

    if output.shape == (2, 21, 256, 256):
        print("✓ 前向传播测试通过")

        # 测试简化版U-Net
        simple_model = create_unet(in_channels=3, num_classes=21, simple=True)
        simple_output = simple_model(test_input)

        if simple_output.shape == (2, 21, 256, 256):
            print("✓ 简化版U-Net测试通过")
            return True
        else:
            print("✗ 简化版U-Net测试失败")
            return False
    else:
        print("✗ 前向传播测试失败")
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_unet()
    if success:
        print("\nU-Net测试完成!")
    else:
        print("\nU-Net测试失败!")