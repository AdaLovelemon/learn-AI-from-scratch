"""
2D玩具数据集生成器，用于流模型测试和可视化。
包含高斯混合、环形分布、半月形等经典分布。
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles, make_blobs
from torch.utils.data import Dataset, DataLoader


class ToyDataset2D(Dataset):
    """2D玩具数据集"""

    def __init__(self, n_samples=10000, distribution='gaussian_mixture',
                 noise=0.05, random_state=42):
        """
        参数:
            n_samples: 样本数量
            distribution: 分布类型
                'gaussian': 单高斯分布
                'gaussian_mixture': 高斯混合
                'ring': 环形分布
                'moons': 半月形分布
                'circles': 同心圆分布
                'grid': 网格分布
            noise: 噪声水平
            random_state: 随机种子
        """
        super().__init__()
        self.n_samples = n_samples
        self.distribution = distribution
        self.noise = noise
        self.random_state = random_state

        # 生成数据
        self.data = self._generate_data()

    def _generate_data(self):
        """生成指定分布的数据"""
        np.random.seed(self.random_state)

        if self.distribution == 'gaussian':
            # 单高斯分布
            mean = np.array([0, 0])
            cov = np.array([[1, 0.5], [0.5, 1]])
            data = np.random.multivariate_normal(mean, cov, self.n_samples)

        elif self.distribution == 'gaussian_mixture':
            # 高斯混合分布（2个分量）
            n1 = self.n_samples // 2
            n2 = self.n_samples - n1

            mean1 = np.array([-1, -1])
            cov1 = np.array([[0.5, 0.3], [0.3, 0.5]])
            data1 = np.random.multivariate_normal(mean1, cov1, n1)

            mean2 = np.array([1, 1])
            cov2 = np.array([[0.5, -0.3], [-0.3, 0.5]])
            data2 = np.random.multivariate_normal(mean2, cov2, n2)

            data = np.vstack([data1, data2])

        elif self.distribution == 'ring':
            # 环形分布
            theta = np.random.uniform(0, 2*np.pi, self.n_samples)
            r = np.random.normal(1.0, self.noise, self.n_samples)
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            data = np.column_stack([x, y])

        elif self.distribution == 'moons':
            # 半月形分布
            data, _ = make_moons(n_samples=self.n_samples, noise=self.noise,
                                 random_state=self.random_state)
            # 缩放到[-2, 2]范围
            data = data * 2

        elif self.distribution == 'circles':
            # 同心圆分布
            data, _ = make_circles(n_samples=self.n_samples, noise=self.noise,
                                   factor=0.5, random_state=self.random_state)
            # 缩放到[-2, 2]范围
            data = data * 2

        elif self.distribution == 'grid':
            # 网格分布
            n_per_dim = int(np.sqrt(self.n_samples))
            x = np.linspace(-2, 2, n_per_dim)
            y = np.linspace(-2, 2, n_per_dim)
            xx, yy = np.meshgrid(x, y)
            data = np.column_stack([xx.ravel(), yy.ravel()])
            # 添加噪声
            data += np.random.normal(0, self.noise, data.shape)
            # 如果样本数量不匹配，随机采样
            if len(data) > self.n_samples:
                indices = np.random.choice(len(data), self.n_samples, replace=False)
                data = data[indices]

        else:
            raise ValueError(f"未知分布类型: {self.distribution}")

        return torch.FloatTensor(data)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    def get_density_grid(self, x_range=(-3, 3), y_range=(-3, 3), grid_size=100):
        """
        计算真实分布的概率密度网格

        参数:
            x_range: x轴范围
            y_range: y轴范围
            grid_size: 网格大小

        返回:
            grid: 网格点
            density: 概率密度
        """
        if self.distribution == 'gaussian':
            # 单高斯分布
            mean = np.array([0, 0])
            cov = np.array([[1, 0.5], [0.5, 1]])
            cov_inv = np.linalg.inv(cov)
            norm_factor = 1 / (2 * np.pi * np.sqrt(np.linalg.det(cov)))

        elif self.distribution == 'gaussian_mixture':
            # 高斯混合分布
            mean1 = np.array([-1, -1])
            cov1 = np.array([[0.5, 0.3], [0.3, 0.5]])
            cov1_inv = np.linalg.inv(cov1)
            det1 = np.linalg.det(cov1)

            mean2 = np.array([1, 1])
            cov2 = np.array([[0.5, -0.3], [-0.3, 0.5]])
            cov2_inv = np.linalg.inv(cov2)
            det2 = np.linalg.det(cov2)

            norm_factor1 = 1 / (2 * np.pi * np.sqrt(det1))
            norm_factor2 = 1 / (2 * np.pi * np.sqrt(det2))

        # 创建网格
        x = np.linspace(x_range[0], x_range[1], grid_size)
        y = np.linspace(y_range[0], y_range[1], grid_size)
        xx, yy = np.meshgrid(x, y)
        grid_points = np.column_stack([xx.ravel(), yy.ravel()])

        # 计算概率密度
        if self.distribution == 'gaussian':
            # 单高斯
            diff = grid_points - mean
            exponent = -0.5 * np.sum(diff @ cov_inv * diff, axis=1)
            density = norm_factor * np.exp(exponent)

        elif self.distribution == 'gaussian_mixture':
            # 高斯混合（等权重）
            diff1 = grid_points - mean1
            exponent1 = -0.5 * np.sum(diff1 @ cov1_inv * diff1, axis=1)
            density1 = norm_factor1 * np.exp(exponent1)

            diff2 = grid_points - mean2
            exponent2 = -0.5 * np.sum(diff2 @ cov2_inv * diff2, axis=1)
            density2 = norm_factor2 * np.exp(exponent2)

            density = 0.5 * density1 + 0.5 * density2

        else:
            # 对于其他分布，返回均匀密度（无法解析计算）
            density = np.ones(len(grid_points)) / (x_range[1] - x_range[0]) / (y_range[1] - y_range[0])

        density = density.reshape(grid_size, grid_size)

        return grid_points.reshape(grid_size, grid_size, 2), density

    def visualize(self, ax=None, title=None):
        """可视化数据集"""
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 6))

        data_np = self.data.numpy()
        ax.scatter(data_np[:, 0], data_np[:, 1], s=1, alpha=0.5)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

        if title is None:
            title = f"{self.distribution} (n={self.n_samples})"
        ax.set_title(title)

        return ax


def create_toy_dataloader(distribution='gaussian_mixture', batch_size=128,
                          n_samples=10000, shuffle=True, **kwargs):
    """创建玩具数据集的DataLoader"""
    dataset = ToyDataset2D(
        n_samples=n_samples,
        distribution=distribution,
        **kwargs
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0
    )
    return dataset, dataloader


def test_toy_datasets():
    """测试玩具数据集"""
    print("=" * 60)
    print("测试玩具数据集")
    print("=" * 60)

    try:
        distributions = ['gaussian', 'gaussian_mixture', 'ring', 'moons', 'circles']

        for dist in distributions:
            print(f"\n测试分布: {dist}")
            dataset = ToyDataset2D(n_samples=1000, distribution=dist)
            print(f"  数据集大小: {len(dataset)}")
            print(f"  数据形状: {dataset.data.shape}")
            print(f"  数据范围: [{dataset.data.min():.2f}, {dataset.data.max():.2f}]")

            # 测试批量加载
            dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
            batch = next(iter(dataloader))
            print(f"  批量形状: {batch.shape}")

        # 测试密度网格计算
        print("\n测试密度网格计算...")
        dataset = ToyDataset2D(distribution='gaussian_mixture')
        grid_points, density = dataset.get_density_grid(grid_size=50)
        print(f"  网格点形状: {grid_points.shape}")
        print(f"  密度形状: {density.shape}")
        print(f"  密度范围: [{density.min():.4f}, {density.max():.4f}]")

        print("\n✓ 玩具数据集测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 玩具数据集测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_toy_datasets()
    if success:
        print("\n玩具数据集测试完成!")
    else:
        print("\n玩具数据集测试失败!")