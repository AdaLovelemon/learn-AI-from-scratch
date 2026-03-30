"""
图像数据集加载和预处理。
包含MNIST、CIFAR-10等常用数据集，支持流模型的数据预处理。
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np


class ImageDataset(Dataset):
    """图像数据集包装器"""

    def __init__(self, dataset_name='mnist', train=True, download=True,
                 data_dir='./data', transform=None, dequantize=True):
        """
        参数:
            dataset_name: 数据集名称
                'mnist': MNIST手写数字
                'cifar10': CIFAR-10
                'cifar100': CIFAR-100
                'fashion_mnist': Fashion-MNIST
            train: 是否训练集
            download: 是否下载
            data_dir: 数据目录
            transform: 数据变换
            dequantize: 是否进行去量化（为流模型添加均匀噪声）
        """
        super().__init__()
        self.dataset_name = dataset_name
        self.train = train
        self.dequantize = dequantize

        # 默认变换
        if transform is None:
            transform = self._get_default_transform()

        # 加载数据集
        self.dataset = self._load_dataset(dataset_name, train, download, data_dir, transform)

    def _get_default_transform(self):
        """获取默认数据变换"""
        if self.dataset_name == 'mnist':
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: x * 255.0),  # 转换为0-255范围
            ])
        elif self.dataset_name in ['cifar10', 'cifar100']:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: x * 255.0),
            ])
        elif self.dataset_name == 'fashion_mnist':
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: x * 255.0),
            ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: x * 255.0),
            ])

        return transform

    def _load_dataset(self, name, train, download, data_dir, transform):
        """加载指定数据集"""
        if name == 'mnist':
            dataset = torchvision.datasets.MNIST(
                root=data_dir, train=train, download=download, transform=transform
            )
        elif name == 'cifar10':
            dataset = torchvision.datasets.CIFAR10(
                root=data_dir, train=train, download=download, transform=transform
            )
        elif name == 'cifar100':
            dataset = torchvision.datasets.CIFAR100(
                root=data_dir, train=train, download=download, transform=transform
            )
        elif name == 'fashion_mnist':
            dataset = torchvision.datasets.FashionMNIST(
                root=data_dir, train=train, download=download, transform=transform
            )
        else:
            raise ValueError(f"未知数据集: {name}")

        return dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]

        if self.dequantize:
            # 添加均匀噪声进行去量化
            # 这对于流模型是必要的，因为连续分布无法处理离散数据
            image = image + torch.rand_like(image)
            image = image / 256.0  # 归一化到[0, 1)
        else:
            image = image / 255.0  # 归一化到[0, 1]

        # 应用logit变换（将[0,1]映射到实数域）
        # 为了避免边界问题，使用平滑的logit变换
        image = self._logit_transform(image)

        return image, label

    def _logit_transform(self, x, alpha=1e-5):
        """
        Logit变换：将[0,1]区间映射到实数域

        参数:
            x: 输入张量，值在[0,1]区间
            alpha: 平滑参数，避免边界数值问题

        返回:
            变换后的张量
        """
        # 首先将x缩放到[alpha, 1-alpha]区间
        x = alpha + (1 - 2 * alpha) * x
        # 然后应用logit函数
        return torch.log(x / (1 - x))

    def _inverse_logit_transform(self, y, alpha=1e-5):
        """
        逆Logit变换：将实数域映射回[0,1]区间

        参数:
            y: 输入张量，值在实数域
            alpha: 平滑参数

        返回:
            变换后的张量，值在[0,1]区间
        """
        # 应用sigmoid函数
        x = torch.sigmoid(y)
        # 将[0,1]区间缩放回[alpha, 1-alpha]
        x = (x - alpha) / (1 - 2 * alpha)
        # 裁剪到[0,1]区间
        x = torch.clamp(x, 0, 1)
        return x

    def get_image_shape(self):
        """获取图像形状"""
        sample, _ = self[0]
        return sample.shape

    def get_num_classes(self):
        """获取类别数量"""
        if self.dataset_name == 'mnist':
            return 10
        elif self.dataset_name == 'cifar10':
            return 10
        elif self.dataset_name == 'cifar100':
            return 100
        elif self.dataset_name == 'fashion_mnist':
            return 10
        else:
            raise ValueError(f"未知数据集: {self.dataset_name}")


def create_image_dataloader(dataset_name='mnist', batch_size=64, train=True,
                            shuffle=True, num_workers=0, **kwargs):
    """创建图像数据集的DataLoader"""
    dataset = ImageDataset(dataset_name=dataset_name, train=train, **kwargs)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=train  # 训练时丢弃最后不完整的批次
    )
    return dataset, dataloader


class NoiseDataset(Dataset):
    """噪声数据集（用于GAN等生成模型）"""

    def __init__(self, noise_dim=100, n_samples=10000):
        """
        参数:
            noise_dim: 噪声维度
            n_samples: 样本数量
        """
        super().__init__()
        self.noise_dim = noise_dim
        self.n_samples = n_samples

        # 预生成噪声（可选）
        self.noise = torch.randn(n_samples, noise_dim)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # 每次动态生成噪声，避免内存占用
        return torch.randn(self.noise_dim)

    def get_batch(self, batch_size):
        """获取一批噪声"""
        return torch.randn(batch_size, self.noise_dim)


def test_image_dataset():
    """测试图像数据集"""
    print("=" * 60)
    print("测试图像数据集")
    print("=" * 60)

    try:
        # 测试MNIST数据集
        print("1. 测试MNIST数据集...")
        dataset, dataloader = create_image_dataloader(
            dataset_name='mnist',
            batch_size=32,
            train=True,
            download=True
        )

        print(f"数据集大小: {len(dataset)}")
        print(f"图像形状: {dataset.get_image_shape()}")
        print(f"类别数量: {dataset.get_num_classes()}")

        # 测试批量加载
        batch, labels = next(iter(dataloader))
        print(f"批量形状: {batch.shape}")
        print(f"标签形状: {labels.shape}")
        print(f"数据范围: [{batch.min():.4f}, {batch.max():.4f}]")

        # 测试logit变换的可逆性
        print("\n2. 测试logit变换可逆性...")
        test_tensor = torch.rand(10, 1, 28, 28)
        transformed = dataset._logit_transform(test_tensor)
        reconstructed = dataset._inverse_logit_transform(transformed)

        error = torch.mean((test_tensor - reconstructed) ** 2).item()
        print(f"原始形状: {test_tensor.shape}")
        print(f"变换后范围: [{transformed.min():.4f}, {transformed.max():.4f}]")
        print(f"重建误差: {error:.6f}")

        # 测试CIFAR-10数据集
        print("\n3. 测试CIFAR-10数据集...")
        cifar_dataset, cifar_dataloader = create_image_dataloader(
            dataset_name='cifar10',
            batch_size=16,
            train=False,
            download=True
        )

        print(f"CIFAR-10数据集大小: {len(cifar_dataset)}")
        print(f"CIFAR-10图像形状: {cifar_dataset.get_image_shape()}")

        # 测试噪声数据集
        print("\n4. 测试噪声数据集...")
        noise_dataset = NoiseDataset(noise_dim=100, n_samples=1000)
        noise_sample = noise_dataset[0]
        noise_batch = noise_dataset.get_batch(32)

        print(f"噪声样本形状: {noise_sample.shape}")
        print(f"噪声批量形状: {noise_batch.shape}")
        print(f"噪声范围: [{noise_batch.min():.4f}, {noise_batch.max():.4f}]")

        print("\n✓ 图像数据集测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 图像数据集测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_image_dataset()
    if success:
        print("\n图像数据集测试完成!")
    else:
        print("\n图像数据集测试失败!")