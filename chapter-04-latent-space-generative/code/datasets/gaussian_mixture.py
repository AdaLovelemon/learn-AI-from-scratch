"""
混合高斯分布数据集。
创建二维混合高斯分布，包含5个高斯分量，用于VAE训练。
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.stats import multivariate_normal


class GaussianMixtureDataset(Dataset):
    """二维混合高斯分布数据集"""

    def __init__(self, n_samples=10000, seed=42):
        """
        初始化混合高斯分布数据集。

        参数:
            n_samples: 样本数量（默认：10000）
            seed: 随机种子（默认：42）
        """
        super().__init__()
        self.n_samples = n_samples
        self.seed = seed

        # 设置随机种子
        torch.manual_seed(seed)
        np.random.seed(seed)

        # 定义5个高斯分量的参数
        # 按照要求：1号峰和2号峰离得很近，3号峰和4号峰离得很近
        # 整体看起来像三个主要的峰

        # 混合权重 (π_k)
        self.weights = torch.tensor([0.2, 0.2, 0.25, 0.25, 0.1])

        # 均值 (μ_k) - 二维
        self.means = torch.tensor([
            [-2.0, 0.0],    # 峰1
            [-1.8, 0.3],    # 峰2 (靠近峰1)
            [1.0, 1.5],     # 峰3
            [1.2, 1.3],     # 峰4 (靠近峰3)
            [0.0, -2.0]     # 峰5 (独立的峰)
        ])

        # 协方差矩阵 (Σ_k) - 使用对角协方差
        self.covariances = torch.stack([
            torch.diag(torch.tensor([0.3, 0.3])),      # 峰1
            torch.diag(torch.tensor([0.2, 0.4])),      # 峰2
            torch.diag(torch.tensor([0.4, 0.2])),      # 峰3
            torch.diag(torch.tensor([0.3, 0.3])),      # 峰4
            torch.diag(torch.tensor([0.5, 0.5]))       # 峰5
        ])

        # 生成数据
        self.data = self._generate_data()

    def _generate_data(self):
        """生成混合高斯分布数据"""
        # 根据权重选择分量
        component_indices = torch.multinomial(self.weights, self.n_samples, replacement=True)

        data = []
        for idx in component_indices:
            mean = self.means[idx]
            cov = self.covariances[idx]

            # 从多元高斯分布采样
            sample = torch.distributions.MultivariateNormal(mean, cov).sample()
            data.append(sample)

        return torch.stack(data)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        """返回一个数据样本"""
        return self.data[idx]

    def get_component_params(self):
        """返回混合高斯分布的参数"""
        return {
            'weights': self.weights,
            'means': self.means,
            'covariances': self.covariances
        }

    def sample_from_component(self, component_idx, n_samples=1000):
        """
        从指定分量采样数据

        参数:
            component_idx: 分量索引（0-4）
            n_samples: 采样数量

        返回:
            采样数据
        """
        mean = self.means[component_idx]
        cov = self.covariances[component_idx]

        samples = []
        for _ in range(n_samples):
            sample = torch.distributions.MultivariateNormal(mean, cov).sample()
            samples.append(sample)

        return torch.stack(samples)


def plot_heatmap(dataset, resolution=100, save_path=None):
    """
    绘制混合高斯分布的热力图

    参数:
        dataset: GaussianMixtureDataset实例
        resolution: 网格分辨率（默认：100）
        save_path: 保存路径，可选
    """
    # 获取数据范围
    data = dataset.data.numpy()
    x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
    y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1

    # 创建网格
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                         np.linspace(y_min, y_max, resolution))
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)

    # 计算混合高斯分布在网格点的概率密度
    pdf_values = np.zeros(grid.shape[0])
    params = dataset.get_component_params()
    weights = params['weights'].numpy()
    means = params['means'].numpy()
    covariances = params['covariances'].numpy()

    for i in range(len(weights)):
        rv = multivariate_normal(mean=means[i], cov=covariances[i])
        pdf_values += weights[i] * rv.pdf(grid)

    # 重塑为网格形状
    zz = pdf_values.reshape(xx.shape)

    # 绘制热力图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 热力图
    im = axes[0].imshow(zz, extent=[x_min, x_max, y_min, y_max],
                        origin='lower', aspect='auto', cmap='hot')
    axes[0].set_title('混合高斯分布 - 热力图')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    plt.colorbar(im, ax=axes[0])

    # 散点图
    axes[1].scatter(data[:, 0], data[:, 1], s=1, alpha=0.5, c='blue')
    axes[1].set_title('混合高斯分布 - 采样点')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('y')
    axes[1].grid(True, alpha=0.3)

    # 标记各个分量的均值
    for i, mean in enumerate(means):
        axes[1].scatter(mean[0], mean[1], s=100, c='red', marker='x', linewidths=2)
        axes[1].annotate(f'C{i+1}', (mean[0], mean[1]),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=10, color='red')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"热力图已保存到: {save_path}")

    plt.show()
    return fig


def test_gaussian_mixture():
    """测试混合高斯分布数据集"""
    print("测试混合高斯分布数据集...")

    # 创建数据集
    dataset = GaussianMixtureDataset(n_samples=5000, seed=42)

    # 打印基本信息
    print(f"数据集大小: {len(dataset)}")
    print(f"数据形状: {dataset.data.shape}")
    print(f"数据范围: x∈[{dataset.data[:, 0].min():.2f}, {dataset.data[:, 0].max():.2f}], "
          f"y∈[{dataset.data[:, 1].min():.2f}, {dataset.data[:, 1].max():.2f}]")

    # 检查各分量的参数
    params = dataset.get_component_params()
    print(f"\n混合高斯分布参数:")
    for i in range(5):
        print(f"分量 {i+1}:")
        print(f"  权重: {params['weights'][i]:.3f}")
        print(f"  均值: {params['means'][i].numpy()}")
        print(f"  协方差:\n{params['covariances'][i].numpy()}")

    # 创建数据加载器
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # 测试数据加载器
    batch = next(iter(dataloader))
    print(f"\n批次数据形状: {batch.shape}")
    print(f"批次数据范围: [{batch.min():.2f}, {batch.max():.2f}]")

    # 可视化
    print("\n生成可视化...")
    fig = plot_heatmap(dataset, resolution=80)

    return dataset, dataloader


if __name__ == "__main__":
    dataset, dataloader = test_gaussian_mixture()
    print("\n测试完成!")