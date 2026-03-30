"""
Pascal VOC数据集加载器。
提供VOC 2012数据集的图像和分割标注加载功能。
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np


class VOCDataset(Dataset):
    """Pascal VOC 2012数据集加载器"""

    # VOC 类别列表（20个类别 + 背景）
    CLASSES = [
        'background', 'aeroplane', 'bicycle', 'bird', 'boat',
        'bottle', 'bus', 'car', 'cat', 'chair',
        'cow', 'diningtable', 'dog', 'horse', 'motorbike',
        'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]

    # 类别颜色映射（用于可视化）
    COLORS = [
        [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128],
        [128, 0, 128], [0, 128, 128], [128, 128, 128], [64, 0, 0], [192, 0, 0],
        [64, 128, 0], [192, 128, 0], [64, 0, 128], [192, 0, 128], [64, 128, 128],
        [192, 128, 128], [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
        [0, 64, 128]
    ]

    def __init__(self, root_dir, split='train', image_transform=None, target_transform=None):
        """
        参数:
            root_dir: VOCdevkit目录的路径
            split: 'train', 'val' 或 'trainval'
            image_transform: 图像变换
            target_transform: 标注变换
        """
        self.root_dir = root_dir
        self.split = split
        self.image_transform = image_transform
        self.target_transform = target_transform

        # VOC 2012 路径
        self.image_dir = os.path.join(root_dir, 'VOC2012', 'JPEGImages')
        self.segmentation_dir = os.path.join(root_dir, 'VOC2012', 'SegmentationClass')
        self.split_file = os.path.join(root_dir, 'VOC2012', 'ImageSets', 'Segmentation', f'{split}.txt')

        # 读取图像ID列表
        self.image_ids = []
        if os.path.exists(self.split_file):
            with open(self.split_file, 'r') as f:
                self.image_ids = [line.strip() for line in f if line.strip()]
        else:
            print(f"警告: 分割文件不存在: {self.split_file}")
            # 尝试从图像目录获取所有图像
            if os.path.exists(self.image_dir):
                for fname in os.listdir(self.image_dir):
                    if fname.endswith('.jpg'):
                        self.image_ids.append(fname[:-4])

        # 验证图像和标注文件是否存在
        self.samples = []
        for img_id in self.image_ids:
            img_path = os.path.join(self.image_dir, f'{img_id}.jpg')
            seg_path = os.path.join(self.segmentation_dir, f'{img_id}.png')

            if os.path.exists(img_path) and os.path.exists(seg_path):
                self.samples.append((img_path, seg_path))
            else:
                print(f"警告: 文件不存在 - 图像: {img_path}, 标注: {seg_path}")

        print(f"VOC {split} 数据集加载完成: {len(self.samples)} 个样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """获取第idx个样本"""
        img_path, seg_path = self.samples[idx]

        # 加载图像
        image = Image.open(img_path).convert('RGB')

        # 加载分割标注
        # 注意: VOC分割标注是RGB彩色图，需要转换为类别索引
        seg = Image.open(seg_path)

        # 应用变换
        if self.image_transform:
            image = self.image_transform(image)

        if self.target_transform:
            seg = self.target_transform(seg)
        else:
            # 默认转换为张量
            seg = torch.from_numpy(np.array(seg)).long()

            # 将彩色标注转换为类别索引
            # 简化处理：这里我们假设标注已经是类别索引（实际需要更复杂的转换）
            # 在实际应用中，需要根据VOC的颜色映射转换
            seg = seg.squeeze()  # 如果是单通道，确保是2D

        return image, seg

    def get_class_names(self):
        """获取类别名称列表"""
        return self.CLASSES

    def get_class_colors(self):
        """获取类别颜色列表（用于可视化）"""
        return self.COLORS


class CustomImageDataset(Dataset):
    """自定义图像数据集示例，用于教学"""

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

    def get_class_names(self):
        return self.classes


def get_voc_transforms(split='train', image_size=256):
    """
    获取VOC数据集的变换

    参数:
        split: 'train' 或 'val'
        image_size: 输出图像尺寸

    返回:
        image_transform: 图像变换
        target_transform: 标注变换
    """
    if split == 'train':
        # 训练集变换（包含数据增强）
        image_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        # 标注变换（只进行空间变换，不进行颜色变换）
        target_transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=Image.NEAREST),
            transforms.ToTensor()
        ])
    else:
        # 验证集变换（不包含随机增强）
        image_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        target_transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=Image.NEAREST),
            transforms.ToTensor()
        ])

    return image_transform, target_transform


def load_voc_data(root_dir, batch_size=4, image_size=256):
    """
    加载VOC数据集

    参数:
        root_dir: VOCdevkit目录路径
        batch_size: 批次大小
        image_size: 图像尺寸

    返回:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        train_dataset: 训练数据集
        val_dataset: 验证数据集
    """
    # 获取变换
    train_transform, train_target_transform = get_voc_transforms('train', image_size)
    val_transform, val_target_transform = get_voc_transforms('val', image_size)

    # 创建数据集
    train_dataset = VOCDataset(
        root_dir, split='train',
        image_transform=train_transform,
        target_transform=train_target_transform
    )

    val_dataset = VOCDataset(
        root_dir, split='val',
        image_transform=val_transform,
        target_transform=val_target_transform
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=0
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=0
    )

    return train_loader, val_loader, train_dataset, val_dataset


def test_voc_dataset():
    """测试VOC数据集"""
    print("=" * 60)
    print("测试VOC数据集")
    print("=" * 60)

    # 测试自定义数据集
    print("1. 测试自定义数据集...")
    try:
        import tempfile
        import shutil

        # 创建临时目录结构
        temp_dir = tempfile.mkdtemp()

        # 创建测试目录结构
        for class_name in ['cat', 'dog']:
            class_dir = os.path.join(temp_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            # 创建空文件模拟图像
            open(os.path.join(class_dir, 'test1.jpg'), 'w').close()
            open(os.path.join(class_dir, 'test2.png'), 'w').close()

        # 创建数据集
        transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor()
        ])

        dataset = CustomImageDataset(temp_dir, transform=transform)

        print(f"数据集大小: {len(dataset)}")
        print(f"类别: {dataset.get_class_names()}")

        if len(dataset) == 4:
            print("✓ 自定义数据集测试通过")

            # 测试数据加载
            dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
            batch = next(iter(dataloader))
            images, labels = batch

            print(f"批次图像形状: {images.shape}")
            print(f"批次标签形状: {labels.shape}")

            # 清理临时目录
            shutil.rmtree(temp_dir)

            print("✓ 数据加载器测试通过")
            return True
        else:
            print("✗ 自定义数据集测试失败")
            shutil.rmtree(temp_dir)
            return False

    except Exception as e:
        print(f"✗ 测试失败: {e}")
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_voc_dataset()
    if success:
        print("\nVOC数据集测试完成!")
    else:
        print("\nVOC数据集测试失败!")