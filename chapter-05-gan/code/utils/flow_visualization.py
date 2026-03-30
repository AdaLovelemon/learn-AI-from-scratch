"""
流模型可视化工具。
包含数据分布可视化、生成样本可视化、隐空间操作等。
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.axes_grid1 import make_axes_locatable
import seaborn as sns


def plot_2d_distribution(data, ax=None, title="2D Distribution",
                         color='blue', alpha=0.5, s=1):
    """
    绘制2D数据分布

    参数:
        data: 2D数据，形状为 [n_samples, 2]
        ax: matplotlib轴对象
        title: 标题
        color: 颜色
        alpha: 透明度
        s: 点大小
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    data_np = data.cpu().numpy() if torch.is_tensor(data) else data

    ax.scatter(data_np[:, 0], data_np[:, 1],
               s=s, alpha=alpha, c=color, edgecolors='none')

    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title(title)
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')

    return ax


def plot_density_heatmap(density, x_range=(-3, 3), y_range=(-3, 3),
                         ax=None, title="Density Heatmap", cmap='viridis'):
    """
    绘制概率密度热力图

    参数:
        density: 密度矩阵，形状为 [grid_size, grid_size]
        x_range: x轴范围
        y_range: y轴范围
        ax: matplotlib轴对象
        title: 标题
        cmap: 颜色映射
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    grid_size = density.shape[0]
    x = np.linspace(x_range[0], x_range[1], grid_size)
    y = np.linspace(y_range[0], y_range[1], grid_size)

    im = ax.imshow(density, extent=[x_range[0], x_range[1], y_range[0], y_range[1]],
                   origin='lower', cmap=cmap, aspect='auto')

    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')

    # 添加颜色条
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    plt.colorbar(im, cax=cax)

    return ax


def plot_generated_vs_real(real_data, generated_data, ax=None,
                          title="Real vs Generated"):
    """
    对比真实数据和生成数据

    参数:
        real_data: 真实数据
        generated_data: 生成数据
        ax: matplotlib轴对象列表 [ax1, ax2] 或 None
        title: 总标题
    """
    if ax is None:
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    # 绘制真实数据
    plot_2d_distribution(real_data, ax=ax[0],
                        title="Real Data", color='blue')

    # 绘制生成数据
    plot_2d_distribution(generated_data, ax=ax[1],
                        title="Generated Data", color='red')

    if title:
        fig.suptitle(title, fontsize=14)

    return ax


def plot_latent_space(latent_codes, labels=None, ax=None,
                     title="Latent Space", cmap='tab10'):
    """
    绘制隐空间编码

    参数:
        latent_codes: 隐编码，形状为 [n_samples, latent_dim]
        labels: 类别标签（可选）
        ax: matplotlib轴对象
        title: 标题
        cmap: 颜色映射（用于类别）
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    latent_np = latent_codes.cpu().numpy() if torch.is_tensor(latent_codes) else latent_codes

    if labels is not None:
        labels_np = labels.cpu().numpy() if torch.is_tensor(labels) else labels
        scatter = ax.scatter(latent_np[:, 0], latent_np[:, 1],
                           c=labels_np, cmap=cmap, alpha=0.6,
                           edgecolors='k', linewidths=0.5)

        # 添加颜色条（如果是连续标签）
        if len(np.unique(labels_np)) > 10:
            plt.colorbar(scatter, ax=ax)
    else:
        ax.scatter(latent_np[:, 0], latent_np[:, 1],
                  alpha=0.6, color='blue', edgecolors='k', linewidths=0.5)

    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title(title)
    ax.set_xlabel('z1')
    ax.set_ylabel('z2')

    return ax


def plot_interpolation(interpolations, n_cols=10, figsize=(15, 6)):
    """
    绘制隐空间插值序列

    参数:
        interpolations: 插值序列，形状为 [n_steps, channels, height, width]
        n_cols: 每行显示的图像数量
        figsize: 图像大小
    """
    n_steps = len(interpolations)
    n_rows = (n_steps + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

    if n_rows == 1:
        axes = axes.reshape(1, -1)
    if n_cols == 1:
        axes = axes.reshape(-1, 1)

    for i in range(n_rows):
        for j in range(n_cols):
            idx = i * n_cols + j
            if idx < n_steps:
                img = interpolations[idx]
                if torch.is_tensor(img):
                    img = img.cpu().numpy()

                # 处理图像格式
                if img.ndim == 2:  # 灰度图
                    axes[i, j].imshow(img, cmap='gray')
                elif img.shape[0] == 1:  # 单通道
                    axes[i, j].imshow(img[0], cmap='gray')
                elif img.shape[0] == 3:  # RGB
                    # 将CHW转换为HWC
                    img = np.transpose(img, (1, 2, 0))
                    # 如果经过了logit变换，需要反变换
                    if img.min() < 0 or img.max() > 1:
                        # 假设是logit变换后的数据，应用sigmoid
                        img = 1 / (1 + np.exp(-img))
                    axes[i, j].imshow(np.clip(img, 0, 1))
                else:
                    axes[i, j].imshow(img[0], cmap='gray')

            axes[i, j].axis('off')
            axes[i, j].set_title(f'Step {idx}')

    # 隐藏多余的子图
    for i in range(n_steps, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].axis('off')

    plt.tight_layout()
    return fig, axes


def plot_training_history(history, metrics=['train_loss', 'val_loss'],
                         figsize=(10, 4)):
    """
    绘制训练历史曲线

    参数:
        history: 训练历史字典
        metrics: 要绘制的指标列表
        figsize: 图像大小
    """
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)

    if n_metrics == 1:
        axes = [axes]

    for idx, metric in enumerate(metrics):
        if metric in history:
            epochs = range(1, len(history[metric]) + 1)
            axes[idx].plot(epochs, history[metric], 'b-', label=metric)
            axes[idx].set_xlabel('Epoch')
            axes[idx].set_ylabel(metric)
            axes[idx].set_title(f'{metric} Curve')
            axes[idx].grid(True, alpha=0.3)
            axes[idx].legend()

    plt.tight_layout()
    return fig, axes


def plot_flow_transformation(model, data, n_points=1000,
                           x_range=(-3, 3), y_range=(-3, 3)):
    """
    可视化流模型的变换过程

    参数:
        model: 流模型
        data: 输入数据
        n_points: 采样点数量
        x_range: x轴范围
        y_range: y轴范围
    """
    model.eval()

    # 采样输入点
    if data is None:
        # 均匀采样
        x = np.linspace(x_range[0], x_range[1], int(np.sqrt(n_points)))
        y = np.linspace(y_range[0], y_range[1], int(np.sqrt(n_points)))
        xx, yy = np.meshgrid(x, y)
        data = np.column_stack([xx.ravel(), yy.ravel()])
        data = torch.FloatTensor(data)
    else:
        data = data[:n_points]

    # 变换到隐空间
    with torch.no_grad():
        data = data.to(next(model.parameters()).device)
        latent, _, _ = model(data)

    data_np = data.cpu().numpy()
    latent_np = latent.cpu().numpy()

    # 创建图形
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 原始数据分布
    plot_2d_distribution(data_np, ax=axes[0], title="Input Space")

    # 隐空间分布
    plot_2d_distribution(latent_np, ax=axes[1], title="Latent Space")

    # 变换向量场（简化）
    axes[2].quiver(data_np[:, 0], data_np[:, 1],
                  latent_np[:, 0] - data_np[:, 0],
                  latent_np[:, 1] - data_np[:, 1],
                  alpha=0.5, scale=20, width=0.005)

    axes[2].set_xlim(x_range)
    axes[2].set_ylim(y_range)
    axes[2].set_aspect('equal')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_title("Transformation Vector Field")
    axes[2].set_xlabel('x1')
    axes[2].set_ylabel('x2')

    plt.tight_layout()
    return fig, axes


def plot_model_comparison(models_dict, data, n_samples=1000,
                         figsize=(15, 5)):
    """
    比较不同模型的生成效果

    参数:
        models_dict: 模型字典 {模型名: 模型}
        data: 真实数据
        n_samples: 生成样本数量
        figsize: 图像大小
    """
    n_models = len(models_dict)
    fig, axes = plt.subplots(1, n_models + 1, figsize=figsize)

    # 绘制真实数据
    plot_2d_distribution(data[:n_samples], ax=axes[0], title="Real Data")

    # 绘制每个模型的生成数据
    for idx, (model_name, model) in enumerate(models_dict.items(), 1):
        model.eval()
        with torch.no_grad():
            # 生成样本
            if hasattr(model, 'sample'):
                samples = model.sample(n_samples, device='cpu')
            else:
                # 从标准正态分布采样并反向变换
                z = torch.randn(n_samples, model.base_dist.dim)
                samples = model.inverse(z)

        plot_2d_distribution(samples, ax=axes[idx], title=f"{model_name}")

    plt.tight_layout()
    return fig, axes


def plot_jacobian_heatmap(model, x_range=(-3, 3), y_range=(-3, 3),
                         grid_size=50, ax=None, title="Log-Jacobian Determinant"):
    """
    绘制对数雅可比行列式热力图

    参数:
        model: 流模型
        x_range: x轴范围
        y_range: y轴范围
        grid_size: 网格大小
        ax: matplotlib轴对象
        title: 标题
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    # 创建网格
    x = np.linspace(x_range[0], x_range[1], grid_size)
    y = np.linspace(y_range[0], y_range[1], grid_size)
    xx, yy = np.meshgrid(x, y)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    grid_tensor = torch.FloatTensor(grid_points)

    # 计算对数雅可比行列式
    model.eval()
    with torch.no_grad():
        device = next(model.parameters()).device
        grid_tensor = grid_tensor.to(device)
        _, _, log_det = model(grid_tensor.unsqueeze(0))
        # 由于是批量处理，需要调整
        if log_det.dim() > 0:
            log_det = log_det.mean()

    # 重塑为网格
    log_det_np = log_det.cpu().numpy() if torch.is_tensor(log_det) else log_det
    jacobian_grid = np.full((grid_size, grid_size), log_det_np)

    # 绘制热力图
    im = ax.imshow(jacobian_grid, extent=[x_range[0], x_range[1], y_range[0], y_range[1]],
                   origin='lower', cmap='RdBu_r', aspect='auto', vmin=-5, vmax=5)

    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')

    # 添加颜色条
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    plt.colorbar(im, cax=cax)

    return ax


def test_visualization():
    """测试可视化工具"""
    print("=" * 60)
    print("测试流模型可视化工具")
    print("=" * 60)

    try:
        import matplotlib
        matplotlib.use('Agg')  # 使用非交互式后端

        # 生成测试数据
        print("1. 生成测试数据...")
        n_samples = 1000
        real_data = torch.randn(n_samples, 2)
        generated_data = torch.randn(n_samples, 2) * 0.5 + 1.0

        # 测试2D分布可视化
        print("2. 测试2D分布可视化...")
        fig, ax = plt.subplots(figsize=(6, 6))
        plot_2d_distribution(real_data, ax=ax, title="Test Distribution")
        plt.close(fig)

        # 测试密度热力图
        print("3. 测试密度热力图...")
        grid_size = 50
        x = np.linspace(-3, 3, grid_size)
        y = np.linspace(-3, 3, grid_size)
        xx, yy = np.meshgrid(x, y)
        density = np.exp(-0.5 * (xx**2 + yy**2)) / (2 * np.pi)

        fig, ax = plt.subplots(figsize=(6, 6))
        plot_density_heatmap(density, ax=ax, title="Test Density")
        plt.close(fig)

        # 测试真实vs生成对比
        print("4. 测试真实vs生成对比...")
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        plot_generated_vs_real(real_data, generated_data, ax=axes)
        plt.close(fig)

        # 测试隐空间可视化
        print("5. 测试隐空间可视化...")
        latent_codes = torch.randn(n_samples, 2)
        labels = torch.randint(0, 3, (n_samples,))

        fig, ax = plt.subplots(figsize=(6, 6))
        plot_latent_space(latent_codes, labels, ax=ax)
        plt.close(fig)

        # 测试训练历史可视化
        print("6. 测试训练历史可视化...")
        history = {
            'train_loss': np.random.randn(50).cumsum(),
            'val_loss': np.random.randn(50).cumsum() + 2,
            'train_nll': np.random.randn(50).cumsum() * 0.5,
            'val_nll': np.random.randn(50).cumsum() * 0.5 + 1
        }

        fig, axes = plot_training_history(history, ['train_loss', 'val_loss'])
        plt.close(fig)

        # 测试插值可视化
        print("7. 测试插值可视化...")
        # 创建模拟的插值序列
        interpolations = torch.randn(20, 1, 28, 28)
        fig, axes = plot_interpolation(interpolations, n_cols=10)
        plt.close(fig)

        print("\n✓ 可视化工具测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 可视化工具测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_visualization()
    if success:
        print("\n可视化工具测试完成!")
    else:
        print("\n可视化工具测试失败!")