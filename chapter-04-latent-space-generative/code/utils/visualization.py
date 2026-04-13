"""
可视化工具。
用于可视化训练过程、VAE生成样本、分布拟合效果等。
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.patches import Ellipse
import seaborn as sns
import os


def plot_training_history(train_losses, val_losses=None, recon_losses=None, kl_losses=None,
                          save_path=None, show=True):
    """
    绘制训练历史

    参数:
        train_losses: 训练损失列表
        val_losses: 验证损失列表，可选
        recon_losses: 重建损失列表，可选
        kl_losses: KL损失列表，可选
        save_path: 保存路径，可选
        show: 是否显示图表
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    # 总损失
    ax = axes[0]
    ax.plot(train_losses, label='训练损失', linewidth=2)
    if val_losses is not None:
        ax.plot(val_losses, label='验证损失', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('损失')
    ax.set_title('训练损失')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 重建损失和KL损失
    ax = axes[1]
    if recon_losses is not None:
        ax.plot(recon_losses, label='重建损失', linewidth=2, alpha=0.7)
    if kl_losses is not None:
        ax.plot(kl_losses, label='KL损失', linewidth=2, alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('损失')
    ax.set_title('重建损失和KL损失')
    if recon_losses is not None or kl_losses is not None:
        ax.legend()
    ax.grid(True, alpha=0.3)

    # 损失对数尺度
    ax = axes[2]
    ax.semilogy(train_losses, label='训练损失', linewidth=2)
    if val_losses is not None:
        ax.semilogy(val_losses, label='验证损失', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('损失 (对数尺度)')
    ax.set_title('损失对数尺度')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 损失比率
    ax = axes[3]
    if recon_losses is not None and kl_losses is not None:
        # 确保没有零或负值
        recon_np = np.array(recon_losses)
        kl_np = np.array(kl_losses)
        ratio = recon_np / (kl_np + 1e-8)
        ax.plot(ratio, label='重建损失/KL损失', linewidth=2, color='purple')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('比率')
        ax.set_title('重建损失与KL损失比率')
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, '需要重建损失和KL损失数据',
                horizontalalignment='center',
                verticalalignment='center',
                transform=ax.transAxes)
        ax.set_axis_off()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练历史图已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_generated_vs_real(real_data, generated_data, title='真实数据 vs 生成数据',
                           save_path=None, show=True):
    """
    对比真实数据和生成数据

    参数:
        real_data: 真实数据 [n_samples, 2]
        generated_data: 生成数据 [n_samples, 2]
        title: 图表标题
        save_path: 保存路径，可选
        show: 是否显示图表
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 真实数据
    ax = axes[0]
    ax.scatter(real_data[:, 0], real_data[:, 1], s=1, alpha=0.5, c='blue')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('真实数据')
    ax.grid(True, alpha=0.3)

    # 生成数据
    ax = axes[1]
    ax.scatter(generated_data[:, 0], generated_data[:, 1], s=1, alpha=0.5, c='red')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('生成数据')
    ax.grid(True, alpha=0.3)

    # 叠加对比
    ax = axes[2]
    ax.scatter(real_data[:, 0], real_data[:, 1], s=1, alpha=0.3, c='blue', label='真实')
    ax.scatter(generated_data[:, 0], generated_data[:, 1], s=1, alpha=0.3, c='red', label='生成')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('叠加对比')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"对比图已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_latent_space(model, dataloader, device='cpu', n_samples=1000, save_path=None, show=True):
    """
    可视化潜在空间

    参数:
        model: VAE模型
        dataloader: 数据加载器
        device: 设备
        n_samples: 采样数量
        save_path: 保存路径，可选
        show: 是否显示图表
    """
    model.eval()
    model.to(device)

    # 收集潜在变量
    latents = []
    labels = []

    with torch.no_grad():
        for i, data in enumerate(dataloader):
            if i * dataloader.batch_size >= n_samples:
                break

            if isinstance(data, torch.Tensor):
                x = data.to(device)
                batch_labels = torch.zeros(x.size(0))
            else:
                x = data[0].to(device)
                if len(data) > 1:
                    batch_labels = data[1]
                else:
                    batch_labels = torch.zeros(x.size(0))

            mu, logvar = model.encode(x)
            latents.append(mu.cpu())
            labels.append(batch_labels)

    latents = torch.cat(latents, dim=0)[:n_samples]
    labels = torch.cat(labels, dim=0)[:n_samples]

    # 如果潜在维度>2，使用PCA降维
    if latents.shape[1] > 2:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        latents_2d = pca.fit_transform(latents.numpy())
        explained_var = pca.explained_variance_ratio_.sum()
        print(f"PCA解释方差: {explained_var:.3f}")
    else:
        latents_2d = latents.numpy()

    # 绘制潜在空间
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 散点图
    ax = axes[0]
    scatter = ax.scatter(latents_2d[:, 0], latents_2d[:, 1],
                        c=labels.numpy(), cmap='viridis', s=10, alpha=0.6)
    ax.set_xlabel('潜在维度 1')
    ax.set_ylabel('潜在维度 2')
    ax.set_title('潜在空间分布')
    plt.colorbar(scatter, ax=ax, label='类别')
    ax.grid(True, alpha=0.3)

    # 密度图
    ax = axes[1]
    from scipy.stats import gaussian_kde
    if len(latents_2d) > 100:
        kde = gaussian_kde(latents_2d.T)
        x_min, x_max = latents_2d[:, 0].min(), latents_2d[:, 0].max()
        y_min, y_max = latents_2d[:, 1].min(), latents_2d[:, 1].max()
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                            np.linspace(y_min, y_max, 100))
        zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)

        im = ax.imshow(zz, extent=[x_min, x_max, y_min, y_max],
                      origin='lower', aspect='auto', cmap='hot')
        ax.set_xlabel('潜在维度 1')
        ax.set_ylabel('潜在维度 2')
        ax.set_title('潜在空间密度')
        plt.colorbar(im, ax=ax)
    else:
        ax.text(0.5, 0.5, '数据不足进行密度估计',
                horizontalalignment='center',
                verticalalignment='center',
                transform=ax.transAxes)
        ax.set_axis_off()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"潜在空间图已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig, latents_2d


def plot_reconstruction_quality(model, dataloader, device='cpu', n_examples=10,
                                save_path=None, show=True):
    """
    可视化重建质量

    参数:
        model: VAE模型
        dataloader: 数据加载器
        device: 设备
        n_examples: 示例数量
        save_path: 保存路径，可选
        show: 是否显示图表
    """
    model.eval()
    model.to(device)

    # 获取一批数据
    data_iter = iter(dataloader)
    data = next(data_iter)

    if isinstance(data, torch.Tensor):
        x = data.to(device)
    else:
        x = data[0].to(device)

    # 限制示例数量
    x = x[:n_examples]

    # 重建
    with torch.no_grad():
        recon = model.reconstruct(x)

    # 转换为numpy
    x_np = x.cpu().numpy()
    recon_np = recon.cpu().numpy()

    # 绘制重建对比
    fig, axes = plt.subplots(2, n_examples, figsize=(2*n_examples, 4))

    for i in range(n_examples):
        # 原始数据
        ax = axes[0, i] if n_examples > 1 else axes[0]
        ax.scatter(x_np[i, 0], x_np[i, 1], s=50, c='blue', alpha=0.7)
        ax.set_xlim(x_np[:, 0].min()-0.5, x_np[:, 0].max()+0.5)
        ax.set_ylim(x_np[:, 1].min()-0.5, x_np[:, 1].max()+0.5)
        if i == 0:
            ax.set_ylabel('原始')

        # 重建数据
        ax = axes[1, i] if n_examples > 1 else axes[1]
        ax.scatter(recon_np[i, 0], recon_np[i, 1], s=50, c='red', alpha=0.7)
        ax.set_xlim(recon_np[:, 0].min()-0.5, recon_np[:, 0].max()+0.5)
        ax.set_ylim(recon_np[:, 1].min()-0.5, recon_np[:, 1].max()+0.5)
        if i == 0:
            ax.set_ylabel('重建')

        # 隐藏坐标轴标签
        if i > 0:
            axes[0, i].set_yticklabels([])
            axes[1, i].set_yticklabels([])

    plt.suptitle('重建质量对比', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"重建质量图已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_kl_comparison(forward_kl_results, reverse_kl_results, save_path=None, show=True):
    """
    对比前向KL和反向KL的训练效果

    参数:
        forward_kl_results: 前向KL训练结果字典
        reverse_kl_results: 反向KL训练结果字典
        save_path: 保存路径，可选
        show: 是否显示图表
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 训练损失对比
    ax = axes[0, 0]
    if 'train_losses' in forward_kl_results:
        ax.plot(forward_kl_results['train_losses'], label='前向KL', linewidth=2)
    if 'train_losses' in reverse_kl_results:
        ax.plot(reverse_kl_results['train_losses'], label='反向KL', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('训练损失')
    ax.set_title('训练损失对比')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 重建损失对比
    ax = axes[0, 1]
    if 'recon_losses' in forward_kl_results:
        ax.plot(forward_kl_results['recon_losses'], label='前向KL', linewidth=2)
    if 'recon_losses' in reverse_kl_results:
        ax.plot(reverse_kl_results['recon_losses'], label='反向KL', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('重建损失')
    ax.set_title('重建损失对比')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # KL损失对比
    ax = axes[1, 0]
    if 'kl_losses' in forward_kl_results:
        ax.plot(forward_kl_results['kl_losses'], label='前向KL', linewidth=2)
    if 'kl_losses' in reverse_kl_results:
        ax.plot(reverse_kl_results['kl_losses'], label='反向KL', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('KL损失')
    ax.set_title('KL损失对比')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 生成样本分布对比（示例）
    ax = axes[1, 1]
    ax.text(0.5, 0.5, '生成样本分布对比\n(需要实际生成数据)',
            horizontalalignment='center',
            verticalalignment='center',
            transform=ax.transAxes)
    ax.set_axis_off()

    plt.suptitle('前向KL vs 反向KL 对比分析', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"KL对比图已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def test_visualization():
    """测试可视化工具"""
    print("测试可视化工具...")

    # 创建测试数据
    np.random.seed(42)
    n_samples = 1000

    # 真实数据（混合高斯）
    real_data = np.random.randn(n_samples, 2)
    real_data[:n_samples//2, 0] += 2  # 偏移一部分数据

    # 生成数据（不同的分布）
    generated_data = np.random.randn(n_samples, 2) * 0.8
    generated_data[:, 0] += 1

    # 测试训练历史可视化
    print("测试训练历史可视化...")
    train_losses = np.exp(-np.linspace(0, 5, 100)) + np.random.randn(100) * 0.05
    val_losses = np.exp(-np.linspace(0, 5, 50)) + np.random.randn(50) * 0.03
    recon_losses = np.exp(-np.linspace(0, 5, 100)) * 0.8 + np.random.randn(100) * 0.02
    kl_losses = np.exp(-np.linspace(0, 5, 100)) * 0.2 + np.random.randn(100) * 0.01

    fig1 = plot_training_history(
        train_losses, val_losses, recon_losses, kl_losses,
        save_path='./test_training_history.png' if False else None,
        show=False
    )

    # 测试生成vs真实对比
    print("测试生成vs真实对比...")
    fig2 = plot_generated_vs_real(
        real_data, generated_data,
        title='测试: 真实数据 vs 生成数据',
        save_path='./test_comparison.png' if False else None,
        show=False
    )

    # 测试KL对比
    print("测试KL对比...")
    forward_results = {
        'train_losses': np.exp(-np.linspace(0, 5, 100)) + np.random.randn(100) * 0.05,
        'recon_losses': np.exp(-np.linspace(0, 5, 100)) * 0.7 + np.random.randn(100) * 0.02,
        'kl_losses': np.exp(-np.linspace(0, 5, 100)) * 0.3 + np.random.randn(100) * 0.01
    }

    reverse_results = {
        'train_losses': np.exp(-np.linspace(0, 5, 100)) * 0.8 + np.random.randn(100) * 0.05,
        'recon_losses': np.exp(-np.linspace(0, 5, 100)) * 0.5 + np.random.randn(100) * 0.02,
        'kl_losses': np.exp(-np.linspace(0, 5, 100)) * 0.5 + np.random.randn(100) * 0.01
    }

    fig3 = plot_kl_comparison(
        forward_results, reverse_results,
        save_path='./test_kl_comparison.png' if False else None,
        show=False
    )

    # 清理（不实际保存文件）
    import matplotlib.pyplot as plt
    plt.close('all')

    print("可视化工具测试完成!")
    return fig1, fig2, fig3


if __name__ == "__main__":
    test_visualization()