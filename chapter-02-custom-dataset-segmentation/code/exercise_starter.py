"""
第二章练习：自定义数据集与图像分割
基础代码框架，你需要完成标有 TODO 的部分
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# 1. Pascal VOC 数据集加载器
# ============================================================================

class VOCDataset(Dataset):
    """Pascal VOC 2012 数据集加载器"""

    # VOC 类别列表（20个类别 + 背景）
    CLASSES = [
        'background', 'aeroplane', 'bicycle', 'bird', 'boat',
        'bottle', 'bus', 'car', 'cat', 'chair',
        'cow', 'diningtable', 'dog', 'horse', 'motorbike',
        'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]

    def __init__(self, root_dir, split='train', transform=None, target_transform=None):
        """
        参数:
            root_dir: VOCdevkit目录的路径
            split: 'train' 或 'val'
            transform: 图像变换
            target_transform: 标注变换
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        # VOC 2012 路径
        self.image_dir = os.path.join(root_dir, 'VOC2012', 'JPEGImages')
        self.segmentation_dir = os.path.join(root_dir, 'VOC2012', 'SegmentationClass')
        self.split_file = os.path.join(root_dir, 'VOC2012', 'ImageSets', 'Segmentation', f'{split}.txt')

        # TODO: 从split_file读取图像ID列表
        # 提示: 每行是一个图像ID（如 '2007_000032'）
        self.image_ids = []

        # 验证图像和标注文件是否存在
        self.samples = []
        for img_id in self.image_ids:
            img_path = os.path.join(self.image_dir, f'{img_id}.jpg')
            seg_path = os.path.join(self.segmentation_dir, f'{img_id}.png')

            if os.path.exists(img_path) and os.path.exists(seg_path):
                self.samples.append((img_path, seg_path))
            else:
                print(f"警告: 文件不存在 - 图像: {img_path}, 标注: {seg_path}")

    def __len__(self):
        # TODO: 返回数据集大小
        pass

    def __getitem__(self, idx):
        """
        返回第idx个样本

        返回:
            image: 预处理后的图像张量
            target: 预处理后的分割标注张量
        """
        img_path, seg_path = self.samples[idx]

        # TODO: 加载图像和分割标注
        # 提示: 使用Image.open加载，分割标注是PNG格式

        # TODO: 应用变换
        # 注意: 图像和标注需要应用相同的空间变换（如裁剪、翻转）
        # 但颜色变换只应用于图像

        # 返回图像和标注
        pass

# ============================================================================
# 2. 数据预处理
# ============================================================================

def get_transforms(split='train', image_size=256):
    """
    获取数据变换

    参数:
        split: 'train' 或 'val'
        image_size: 输出图像尺寸

    返回:
        image_transform: 图像变换
        target_transform: 标注变换
    """
    if split == 'train':
        # TODO: 实现训练集变换（包含数据增强）
        # 建议: 随机缩放、随机裁剪、随机水平翻转
        image_transform = transforms.Compose([
            # 请补充图像变换
        ])
    else:
        # TODO: 实现验证集变换（不包含随机增强）
        # 建议: 调整大小、中心裁剪
        image_transform = transforms.Compose([
            # 请补充图像变换
        ])

    # 标注变换（只进行空间变换，不进行颜色变换）
    # TODO: 实现标注变换
    target_transform = transforms.Compose([
        # 请补充标注变换
    ])

    return image_transform, target_transform

# ============================================================================
# 3. U-Net 模型
# ============================================================================

class UNet(nn.Module):
    """U-Net 分割模型"""

    def __init__(self, in_channels=3, num_classes=21):
        """
        参数:
            in_channels: 输入通道数（RGB图像为3）
            num_classes: 输出类别数（VOC为21）
        """
        super(UNet, self).__init__()

        # TODO: 实现编码器（下采样）
        # 建议: 4个编码器块，每个块包含两个卷积层+ReLU
        # 每个编码器块后接最大池化（最后一个除外）

        # TODO: 实现瓶颈层
        # 建议: 两个卷积层+ReLU

        # TODO: 实现解码器（上采样）
        # 建议: 4个解码器块，每个块包含上采样、跳跃连接、两个卷积层+ReLU

        # TODO: 实现输出层
        # 建议: 1×1卷积，输出通道数等于num_classes

    def forward(self, x):
        # TODO: 实现前向传播
        # 注意: 需要保存编码器的特征图用于跳跃连接
        pass

# ============================================================================
# 4. 训练和评估函数
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, device):
    """
    训练一个epoch

    参数:
        model: 模型
        dataloader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 设备

    返回:
        avg_loss: 平均损失
        miou: 平均IoU
    """
    model.train()
    total_loss = 0.0
    total_miou = 0.0
    num_batches = 0

    for batch_idx, (images, targets) in enumerate(dataloader):
        images = images.to(device)
        targets = targets.to(device)

        # TODO: 前向传播
        # TODO: 计算损失
        # TODO: 反向传播和优化

        # TODO: 计算当前批次的mIoU

        # 更新统计信息
        total_loss += loss.item()
        total_miou += batch_miou
        num_batches += 1

        if batch_idx % 10 == 0:
            print(f'训练进度: [{batch_idx}/{len(dataloader)}] - '
                  f'损失: {loss.item():.4f}, mIoU: {batch_miou:.4f}')

    avg_loss = total_loss / num_batches
    avg_miou = total_miou / num_batches

    return avg_loss, avg_miou

def evaluate(model, dataloader, criterion, device, num_classes=21):
    """
    评估模型

    参数:
        model: 模型
        dataloader: 评估数据加载器
        criterion: 损失函数
        device: 设备
        num_classes: 类别数

    返回:
        avg_loss: 平均损失
        miou: 平均IoU
        per_class_iou: 每个类别的IoU
    """
    model.eval()
    total_loss = 0.0
    total_miou = 0.0
    num_batches = 0

    # 用于累积每个类别的IoU
    class_intersection = torch.zeros(num_classes, device=device)
    class_union = torch.zeros(num_classes, device=device)

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)

            # TODO: 前向传播
            # TODO: 计算损失

            # TODO: 计算预测的分割图（取argmax）

            # TODO: 计算当前批次的IoU统计量

            # 更新统计信息
            total_loss += loss.item()
            num_batches += 1

    # TODO: 计算每个类别的IoU和平均IoU

    return avg_loss, miou, per_class_iou

# ============================================================================
# 5. mIoU 计算函数
# ============================================================================

def calculate_iou(pred_mask, true_mask, num_classes, ignore_index=255):
    """
    计算IoU

    参数:
        pred_mask: 预测的分割图 [B, H, W] 或 [H, W]
        true_mask: 真实的分割图 [B, H, W] 或 [H, W]
        num_classes: 类别数量
        ignore_index: 忽略的像素值

    返回:
        ious: 每个类别的IoU列表
    """
    # TODO: 实现IoU计算
    pass

# ============================================================================
# 6. 可视化函数
# ============================================================================

def visualize_sample(image, true_mask, pred_mask=None, save_path='sample.png'):
    """
    可视化样本

    参数:
        image: 原始图像 [C, H, W]
        true_mask: 真实标注 [H, W]
        pred_mask: 预测标注 [H, W] (可选)
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 3 if pred_mask is not None else 2, figsize=(12, 4))

    # 反归一化图像
    image_np = image.numpy().transpose(1, 2, 0)
    image_np = image_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    image_np = np.clip(image_np, 0, 1)

    # 显示原始图像
    axes[0].imshow(image_np)
    axes[0].set_title('原始图像')
    axes[0].axis('off')

    # 显示真实标注
    axes[1].imshow(true_mask, cmap='tab20', vmin=0, vmax=20)
    axes[1].set_title('真实标注')
    axes[1].axis('off')

    # 显示预测标注（如果有）
    if pred_mask is not None:
        axes[2].imshow(pred_mask, cmap='tab20', vmin=0, vmax=20)
        axes[2].set_title('预测标注')
        axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"样本已保存为 {save_path}")

# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数"""
    print("=" * 60)
    print("Pascal VOC 图像分割练习")
    print("=" * 60)

    # 设置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 数据目录（请根据实际情况修改）
    voc_root = "./VOCdevkit"  # TODO: 修改为你的VOC数据路径

    # 检查数据目录
    if not os.path.exists(voc_root):
        print(f"警告: VOC数据目录不存在: {voc_root}")
        print("请下载Pascal VOC 2012数据集并解压到该目录")
        return

    # 创建数据加载器
    print("\n1. 创建数据加载器...")

    # TODO: 获取变换
    train_transform, train_target_transform = get_transforms('train')
    val_transform, val_target_transform = get_transforms('val')

    # TODO: 创建数据集
    train_dataset = None  # 请替换为实际创建
    val_dataset = None    # 请替换为实际创建

    # TODO: 创建数据加载器
    train_loader = None  # 请替换为实际创建
    val_loader = None    # 请替换为实际创建

    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")

    # 创建模型
    print("\n2. 创建U-Net模型...")
    model = UNet(in_channels=3, num_classes=21).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 测试模型前向传播
    print("\n3. 测试模型前向传播...")
    test_input = torch.randn(2, 3, 256, 256).to(device)
    try:
        output = model(test_input)
        print(f"输入形状: {test_input.shape}")
        print(f"输出形状: {output.shape}")
        print("前向传播测试通过!")
    except Exception as e:
        print(f"前向传播测试失败: {e}")
        print("请检查模型实现")

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss(ignore_index=255)  # 忽略边界像素
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # 训练配置
    num_epochs = 10
    print(f"\n4. 开始训练 ({num_epochs}个epoch)...")

    best_miou = 0.0

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 40)

        # TODO: 训练一个epoch
        train_loss, train_miou = 0.0, 0.0  # 请替换为实际调用

        # TODO: 评估
        val_loss, val_miou, per_class_iou = 0.0, 0.0, []  # 请替换为实际调用

        print(f"训练 - 损失: {train_loss:.4f}, mIoU: {train_miou:.4f}")
        print(f"验证 - 损失: {val_loss:.4f}, mIoU: {val_miou:.4f}")

        # 保存最佳模型
        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(model.state_dict(), 'best_unet.pth')
            print(f"保存最佳模型 (mIoU: {best_miou:.4f})")

    print(f"\n最佳验证 mIoU: {best_miou:.4f}")
    print("\n练习完成!")
    print("提示: 请完成所有TODO部分，使模型能够正确训练和评估。")

if __name__ == "__main__":
    main()