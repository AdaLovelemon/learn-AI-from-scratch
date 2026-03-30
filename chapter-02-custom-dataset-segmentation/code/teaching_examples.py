"""
第二章教学示例代码
包含：ResNet示例、自定义Dataset、ImageFolder、U-Net、mIoU计算等
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets, models
import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# 1. ResNet 示例
# ============================================================================

class BasicBlock(nn.Module):
    """ResNet基础残差块"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        # 跳跃连接
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels * self.expansion,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels * self.expansion)
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(identity)  # 跳跃连接
        out = self.relu(out)

        return out

class SimpleResNet(nn.Module):
    """简化的ResNet模型"""
    def __init__(self, block, num_blocks, num_classes=10):
        super(SimpleResNet, self).__init__()
        self.in_channels = 64

        # 初始卷积层
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # 残差块层
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # 分类头
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []

        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

def demo_resnet():
    """演示ResNet模型"""
    print("=" * 60)
    print("ResNet 演示")
    print("=" * 60)

    # 创建模型（ResNet-18结构：4层，每层2个块）
    model = SimpleResNet(BasicBlock, [2, 2, 2, 2], num_classes=10)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 测试前向传播
    test_input = torch.randn(4, 3, 32, 32)  # batch_size=4, CIFAR-10尺寸
    output = model(test_input)

    print(f"输入形状: {test_input.shape}")
    print(f"输出形状: {output.shape}")
    print("前向传播测试通过!")

    return model

# ============================================================================
# 2. 自定义 Dataset 示例
# ============================================================================

class CustomImageDataset(Dataset):
    """自定义图像数据集示例"""
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.samples = []

        # 假设目录结构：class_name/image.jpg
        for class_name in os.listdir(image_dir):
            class_dir = os.path.join(image_dir, class_name)
            if os.path.isdir(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(class_dir, img_name)
                        self.samples.append((img_path, class_name))

        # 创建类别映射
        self.classes = sorted(set([sample[1] for sample in self.samples]))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        print(f"找到 {len(self.samples)} 张图片，{len(self.classes)} 个类别")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, class_name = self.samples[idx]

        # 加载图像
        image = Image.open(img_path).convert('RGB')

        # 获取标签
        label = self.class_to_idx[class_name]

        # 应用变换
        if self.transform:
            image = self.transform(image)

        return image, label

def demo_custom_dataset():
    """演示自定义数据集"""
    print("\n" + "=" * 60)
    print("自定义 Dataset 演示")
    print("=" * 60)

    # 创建模拟数据目录（仅演示，实际需要真实数据）
    demo_dir = "./demo_data"
    os.makedirs(demo_dir, exist_ok=True)

    # 创建变换
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    # 创建数据集
    dataset = CustomImageDataset(demo_dir, transform=transform)

    print(f"数据集大小: {len(dataset)}")
    print(f"类别: {dataset.classes}")

    # 创建数据加载器
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    print("数据加载器创建成功")

    return dataset

# ============================================================================
# 3. ImageFolder 示例
# ============================================================================

def demo_imagefolder():
    """演示ImageFolder使用"""
    print("\n" + "=" * 60)
    print("ImageFolder 演示")
    print("=" * 60)

    # 注意：需要真实数据目录才能运行
    print("ImageFolder 需要特定目录结构:")
    print("data/")
    print("├── class1/")
    print("│   ├── img1.jpg")
    print("│   └── img2.jpg")
    print("└── class2/")
    print("    ├── img1.jpg")
    print("    └── img2.jpg")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # 示例代码（注释掉，因为没有真实数据）
    # dataset = datasets.ImageFolder(root='./data', transform=transform)
    # print(f"数据集大小: {len(dataset)}")
    # print(f"类别: {dataset.classes}")

    print("ImageFolder 演示完成（需要真实数据目录）")

# ============================================================================
# 4. U-Net 模型示例
# ============================================================================

class UNetBlock(nn.Module):
    """U-Net基础块"""
    def __init__(self, in_channels, out_channels):
        super(UNetBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class SimpleUNet(nn.Module):
    """简化的U-Net模型"""
    def __init__(self, in_channels=3, num_classes=21):
        super(SimpleUNet, self).__init__()

        # 编码器（下采样）
        self.enc1 = UNetBlock(in_channels, 64)
        self.enc2 = UNetBlock(64, 128)
        self.enc3 = UNetBlock(128, 256)
        self.enc4 = UNetBlock(256, 512)

        # 池化层
        self.pool = nn.MaxPool2d(2)

        # 瓶颈层
        self.bottleneck = UNetBlock(512, 1024)

        # 上采样层
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = UNetBlock(1024, 512)  # 1024 = 512(上采样) + 512(跳跃连接)

        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = UNetBlock(512, 256)

        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = UNetBlock(256, 128)

        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = UNetBlock(128, 64)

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
        dec4 = torch.cat([dec4, enc4], dim=1)  # 跳跃连接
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

def demo_unet():
    """演示U-Net模型"""
    print("\n" + "=" * 60)
    print("U-Net 演示")
    print("=" * 60)

    # 创建模型
    model = SimpleUNet(in_channels=3, num_classes=21)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 测试前向传播
    test_input = torch.randn(2, 3, 256, 256)  # batch_size=2, 256x256图像
    output = model(test_input)

    print(f"输入形状: {test_input.shape}")
    print(f"输出形状: {output.shape}")
    print("前向传播测试通过!")

    return model

# ============================================================================
# 5. mIoU 计算示例
# ============================================================================

def calculate_iou(pred_mask, true_mask, num_classes, ignore_index=255):
    """
    计算每个类别的IoU

    参数:
        pred_mask: 预测的分割图 [H, W] 或 [B, H, W]
        true_mask: 真实的分割图 [H, W] 或 [B, H, W]
        num_classes: 类别数量（包括背景）
        ignore_index: 忽略的像素值

    返回:
        ious: 每个类别的IoU列表
    """
    # 确保是2D张量
    if pred_mask.dim() == 3:
        pred_mask = pred_mask.view(-1)
        true_mask = true_mask.view(-1)

    # 创建忽略掩码
    ignore_mask = (true_mask == ignore_index)

    # 移除忽略的像素
    pred_mask = pred_mask[~ignore_mask]
    true_mask = true_mask[~ignore_mask]

    ious = []

    for cls in range(num_classes):
        pred_cls = (pred_mask == cls)
        true_cls = (true_mask == cls)

        intersection = (pred_cls & true_cls).sum().float()
        union = (pred_cls | true_cls).sum().float()

        if union == 0:
            # 如果没有该类的真实样本，IoU设为NaN
            ious.append(float('nan'))
        else:
            ious.append((intersection / union).item())

    return ious

def calculate_miou(pred_mask, true_mask, num_classes, ignore_index=255):
    """
    计算平均IoU（mIoU）

    参数:
        pred_mask: 预测的分割图
        true_mask: 真实的分割图
        num_classes: 类别数量
        ignore_index: 忽略的像素值

    返回:
        miou: 平均IoU（忽略NaN值）
    """
    ious = calculate_iou(pred_mask, true_mask, num_classes, ignore_index)

    # 过滤NaN值
    valid_ious = [iou for iou in ious if not np.isnan(iou)]

    if len(valid_ious) == 0:
        return 0.0

    miou = np.mean(valid_ious)
    return miou

def demo_miou():
    """演示mIoU计算"""
    print("\n" + "=" * 60)
    print("mIoU 计算演示")
    print("=" * 60)

    # 创建模拟数据
    batch_size = 2
    height, width = 10, 10
    num_classes = 3

    # 真实分割图
    true_mask = torch.randint(0, num_classes, (batch_size, height, width))

    # 预测分割图（模拟80%准确率）
    pred_mask = true_mask.clone()

    # 添加一些错误
    error_mask = torch.rand_like(pred_mask.float()) < 0.2
    pred_mask[error_mask] = torch.randint(0, num_classes, error_mask.sum().shape)

    # 计算IoU
    for i in range(batch_size):
        ious = calculate_iou(pred_mask[i], true_mask[i], num_classes)
        miou = calculate_miou(pred_mask[i], true_mask[i], num_classes)

        print(f"\n样本 {i}:")
        for cls, iou in enumerate(ious):
            print(f"  类别 {cls}: IoU = {iou:.3f}")
        print(f"  mIoU = {miou:.3f}")

    # 批量计算
    batch_miou = calculate_miou(pred_mask, true_mask, num_classes)
    print(f"\n批量 mIoU: {batch_miou:.3f}")

# ============================================================================
# 主函数
# ============================================================================

def main():
    """运行所有演示"""
    print("第二章教学示例")
    print()

    # 1. ResNet演示
    resnet_model = demo_resnet()

    # 2. 自定义Dataset演示
    try:
        dataset = demo_custom_dataset()
    except Exception as e:
        print(f"自定义Dataset演示失败: {e}")

    # 3. ImageFolder演示
    demo_imagefolder()

    # 4. U-Net演示
    unet_model = demo_unet()

    # 5. mIoU计算演示
    demo_miou()

    print("\n" + "=" * 60)
    print("所有演示完成!")
    print("=" * 60)

if __name__ == "__main__":
    main()