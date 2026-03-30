"""
GAN可视化工具。
包含GAN训练过程可视化、生成样本可视化、隐空间操作等。
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import seaborn as sns


def plot_gan_training_history(history, figsize=(12, 4)):
    """
    绘制GAN训练历史曲线

    参数:
        history: 训练历史字典
        figsize: 图像大小
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # 生成器和判别器损失
    if 'g_loss' in history and 'd_loss' in history:
        epochs = range(1, len(history['g_loss']) + 1)
        axes[0].plot(epochs, history['g_loss'], 'b-', label='Generator Loss')
        axes[0].plot(epochs, history['d_loss'], 'r-', label='Discriminator Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Generator vs Discriminator Loss')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

    # 判别器输出
    if 'd_real' in history and 'd_fake' in history:
        epochs = range(1, len(history['d_real']) + 1)
        axes[1].plot(epochs, history['d_real'], 'g-', label='D(x) - Real')
        axes[1].plot(epochs, history['d_fake'], 'm-', label='D(G(z)) - Fake')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Discriminator Output')
        axes[1].set_title('Discriminator Output Statistics')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        axes[1].axhline(y=0.5, color='k', linestyle='--', alpha=0.3)

    # 学习率
    if 'g_lr' in history and 'd_lr' in history:
        epochs = range(1, len(history['g_lr']) + 1)
        axes[2].plot(epochs, history['g_lr'], 'b-', label='Generator LR')
        axes[2].plot(epochs, history['d_lr'], 'r-', label='Discriminator LR')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Learning Rate')
        axes[2].set_title('Learning Rate Schedule')
        axes[2].grid(True, alpha=0.3)
        axes[2].legend()

    plt.tight_layout()
    return fig, axes


def plot_gan_samples(samples, n_cols=8, figsize=(15, 15), title="Generated Samples"):
    """
    绘制GAN生成样本网格

    参数:
        samples: 生成样本，形状为 [n_samples, channels, height, width]
        n_cols: 每行显示的图像数量
        figsize: 图像大小
        title: 总标题
    """
    n_samples = len(samples)
    n_rows = (n_samples + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

    if n_rows == 1:
        axes = axes.reshape(1, -1)
    if n_cols == 1:
        axes = axes.reshape(-1, 1)

    for i in range(n_rows):
        for j in range(n_cols):
            idx = i * n_cols + j
            if idx < n_samples:
                img = samples[idx]
                if torch.is_tensor(img):
                    img = img.cpu().numpy()

                # 处理图像格式
                if img.ndim == 2:  # 灰度图
                    axes[i, j].imshow(img, cmap='gray')
                elif img.shape[0] == 1:  # 单通道
                    # 如果经过了tanh激活，范围在[-1, 1]，需要映射到[0, 1]
                    if img.min() < 0:
                        img = (img + 1) / 2
                    axes[i, j].imshow(img[0], cmap='gray', vmin=0, vmax=1)
                elif img.shape[0] == 3:  # RGB
                    # 将CHW转换为HWC
                    img = np.transpose(img, (1, 2, 0))
                    # 如果经过了tanh激活，范围在[-1, 1]，需要映射到[0, 1]
                    if img.min() < 0:
                        img = (img + 1) / 2
                    axes[i, j].imshow(np.clip(img, 0, 1))
                else:
                    axes[i, j].imshow(img[0], cmap='gray')

            axes[i, j].axis('off')
            if idx < n_samples:
                axes[i, j].set_title(f'Sample {idx+1}')

    # 隐藏多余的子图
    for i in range(n_samples, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].axis('off')

    if title:
        fig.suptitle(title, fontsize=16, y=1.02)

    plt.tight_layout()
    return fig, axes


def plot_noise_space_interpolation(generator, z1, z2, num_steps=10,
                                 n_cols=10, figsize=(15, 6)):
    """
    在噪声空间进行插值并可视化

    参数:
        generator: 生成器
        z1: 起始噪声向量
        z2: 结束噪声向量
        num_steps: 插值步数
        n_cols: 每行显示的图像数量
        figsize: 图像大小
    """
    generator.eval()

    with torch.no_grad():
        # 线性插值
        alphas = torch.linspace(0, 1, num_steps, device=z1.device)
        interpolations = []
        for alpha in alphas:
            z = (1 - alpha) * z1 + alpha * z2
            img = generator(z)
            interpolations.append(img.squeeze(0))

        interpolations = torch.stack(interpolations)

    # 绘制插值序列
    return plot_gan_samples(interpolations, n_cols=n_cols, figsize=figsize,
                           title="Noise Space Interpolation")


def plot_latent_space_manifold(generator, latent_dim=2, n_points=20,
                             range_min=-3, range_max=3, figsize=(10, 10)):
    """
    绘制隐空间流形（适用于2D隐空间）

    参数:
        generator: 生成器
        latent_dim: 隐空间维度（必须为2）
        n_points: 每个维度的采样点数
        range_min: 采样范围最小值
        range_max: 采样范围最大值
        figsize: 图像大小
    """
    if latent_dim != 2:
        raise ValueError("此函数仅支持2D隐空间可视化")

    generator.eval()

    # 创建网格
    z1 = np.linspace(range_min, range_max, n_points)
    z2 = np.linspace(range_min, range_max, n_points)
    z_grid = np.array(np.meshgrid(z1, z2))
    z_grid = z_grid.transpose(1, 2, 0).reshape(-1, 2)

    # 生成图像
    with torch.no_grad():
        z_tensor = torch.FloatTensor(z_grid).to(next(generator.parameters()).device)
        images = generator(z_tensor)
        images = images.cpu().numpy()

    # 创建大图
    img_size = images.shape[2]
    big_img = np.zeros((n_points * img_size, n_points * img_size, 3))

    for i in range(n_points):
        for j in range(n_points):
            idx = i * n_points + j
            img = images[idx]

            # 处理图像格式
            if img.shape[0] == 1:  # 灰度图
                img = np.repeat(img, 3, axis=0)  # 转换为RGB
            elif img.shape[0] == 3:  # RGB
                pass
            else:
                continue

            # 将CHW转换为HWC
            img = np.transpose(img, (1, 2, 0))

            # 如果经过了tanh激活，范围在[-1, 1]，需要映射到[0, 1]
            if img.min() < 0:
                img = (img + 1) / 2

            # 放置到正确位置
            y_start = i * img_size
            y_end = (i + 1) * img_size
            x_start = j * img_size
            x_end = (j + 1) * img_size

            big_img[y_start:y_end, x_start:x_end] = np.clip(img, 0, 1)

    # 绘制
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(big_img, extent=[range_min, range_max, range_min, range_max])
    ax.set_xlabel('z1')
    ax.set_ylabel('z2')
    ax.set_title('Latent Space Manifold')
    ax.grid(True, alpha=0.3)

    return fig, ax


def plot_gan_comparison(real_images, fake_images, n_samples=16,
                       figsize=(12, 6), title="Real vs Generated Comparison"):
    """
    对比真实图像和生成图像

    参数:
        real_images: 真实图像
        fake_images: 生成图像
        n_samples: 显示的样本数量
        figsize: 图像大小
        title: 标题
    """
    n_samples = min(n_samples, len(real_images), len(fake_images))

    fig, axes = plt.subplots(2, n_samples, figsize=figsize)

    for i in range(n_samples):
        # 真实图像
        real_img = real_images[i]
        if torch.is_tensor(real_img):
            real_img = real_img.cpu().numpy()

        if real_img.shape[0] == 1:  # 灰度图
            axes[0, i].imshow(real_img[0], cmap='gray')
        elif real_img.shape[0] == 3:  # RGB
            real_img = np.transpose(real_img, (1, 2, 0))
            axes[0, i].imshow(np.clip(real_img, 0, 1))
        else:
            axes[0, i].imshow(real_img[0], cmap='gray')

        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Real')

        # 生成图像
        fake_img = fake_images[i]
        if torch.is_tensor(fake_img):
            fake_img = fake_img.cpu().numpy()

        if fake_img.shape[0] == 1:  # 灰度图
            # 如果经过了tanh激活，范围在[-1, 1]，需要映射到[0, 1]
            if fake_img.min() < 0:
                fake_img = (fake_img + 1) / 2
            axes[1, i].imshow(fake_img[0], cmap='gray', vmin=0, vmax=1)
        elif fake_img.shape[0] == 3:  # RGB
            fake_img = np.transpose(fake_img, (1, 2, 0))
            if fake_img.min() < 0:
                fake_img = (fake_img + 1) / 2
            axes[1, i].imshow(np.clip(fake_img, 0, 1))
        else:
            axes[1, i].imshow(fake_img[0], cmap='gray')

        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Generated')

    if title:
        fig.suptitle(title, fontsize=14, y=1.02)

    plt.tight_layout()
    return fig, axes


def plot_feature_maps(features, n_cols=8, figsize=(15, 10), title="Feature Maps"):
    """
    可视化特征图（用于理解判别器）

    参数:
        features: 特征图列表，每个元素形状为 [batch, channels, height, width]
        n_cols: 每行显示的图像数量
        figsize: 图像大小
        title: 标题
    """
    if not features:
        return None, None

    # 选择第一个样本的第一个批次
    feature_maps = features[0][0]  # [channels, height, width]
    n_maps = feature_maps.shape[0]
    n_rows = (n_maps + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

    if n_rows == 1:
        axes = axes.reshape(1, -1)
    if n_cols == 1:
        axes = axes.reshape(-1, 1)

    for i in range(n_rows):
        for j in range(n_cols):
            idx = i * n_cols + j
            if idx < n_maps:
                fm = feature_maps[idx].cpu().numpy()
                im = axes[i, j].imshow(fm, cmap='viridis')
                axes[i, j].axis('off')
                axes[i, j].set_title(f'FM {idx}')

                # 添加颜色条
                plt.colorbar(im, ax=axes[i, j], fraction=0.046, pad=0.04)

    # 隐藏多余的子图
    for i in range(n_maps, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].axis('off')

    if title:
        fig.suptitle(title, fontsize=16, y=1.02)

    plt.tight_layout()
    return fig, axes


def plot_gan_evolution(generator_checkpoints, noise, n_cols=8,
                      figsize=(15, 10), title="GAN Evolution"):
    """
    可视化GAN在训练过程中的演化

    参数:
        generator_checkpoints: 检查点列表 [(epoch, generator_state_dict), ...]
        noise: 固定噪声向量
        n_cols: 每行显示的图像数量
        figsize: 图像大小
        title: 标题
    """
    n_checkpoints = len(generator_checkpoints)
    n_rows = (n_checkpoints + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

    if n_rows == 1:
        axes = axes.reshape(1, -1)
    if n_cols == 1:
        axes = axes.reshape(-1, 1)

    # 创建临时生成器用于加载检查点
    temp_generator = generator_checkpoints[0][1].__class__

    for i in range(n_rows):
        for j in range(n_cols):
            idx = i * n_cols + j
            if idx < n_checkpoints:
                epoch, state_dict = generator_checkpoints[idx]

                # 加载状态字典
                generator = temp_generator()
                generator.load_state_dict(state_dict)
                generator.eval()

                # 生成图像
                with torch.no_grad():
                    img = generator(noise).squeeze(0)

                # 可视化
                img_np = img.cpu().numpy()
                if img_np.shape[0] == 1:  # 灰度图
                    if img_np.min() < 0:
                        img_np = (img_np + 1) / 2
                    axes[i, j].imshow(img_np[0], cmap='gray', vmin=0, vmax=1)
                elif img_np.shape[0] == 3:  # RGB
                    img_np = np.transpose(img_np, (1, 2, 0))
                    if img_np.min() < 0:
                        img_np = (img_np + 1) / 2
                    axes[i, j].imshow(np.clip(img_np, 0, 1))
                else:
                    axes[i, j].imshow(img_np[0], cmap='gray')

                axes[i, j].axis('off')
                axes[i, j].set_title(f'Epoch {epoch}')

    # 隐藏多余的子图
    for i in range(n_checkpoints, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].axis('off')

    if title:
        fig.suptitle(title, fontsize=16, y=1.02)

    plt.tight_layout()
    return fig, axes


def test_gan_visualization():
    """测试GAN可视化工具"""
    print("=" * 60)
    print("测试GAN可视化工具")
    print("=" * 60)

    try:
        import matplotlib
        matplotlib.use('Agg')  # 使用非交互式后端

        # 生成测试数据
        print("1. 生成测试数据...")
        n_samples = 16
        img_size = 28

        # 模拟生成样本
        fake_images = torch.randn(n_samples, 1, img_size, img_size)
        real_images = torch.randn(n_samples, 1, img_size, img_size)

        # 模拟训练历史
        history = {
            'g_loss': np.random.randn(50).cumsum(),
            'd_loss': np.random.randn(50).cumsum() + 2,
            'd_real': np.random.rand(50) * 0.5 + 0.7,
            'd_fake': np.random.rand(50) * 0.3,
            'g_lr': np.linspace(1e-4, 1e-5, 50),
            'd_lr': np.linspace(4e-4, 1e-5, 50)
        }

        # 测试训练历史可视化
        print("2. 测试训练历史可视化...")
        fig, axes = plot_gan_training_history(history)
        plt.close(fig)

        # 测试生成样本可视化
        print("3. 测试生成样本可视化...")
        fig, axes = plot_gan_samples(fake_images, n_cols=4)
        plt.close(fig)

        # 测试对比可视化
        print("4. 测试对比可视化...")
        fig, axes = plot_gan_comparison(real_images, fake_images, n_samples=8)
        plt.close(fig)

        # 测试特征图可视化
        print("5. 测试特征图可视化...")
        # 模拟特征图
        features = [torch.randn(1, 16, 14, 14)]
        fig, axes = plot_feature_maps(features, n_cols=4)
        plt.close(fig)

        print("\n✓ GAN可视化工具测试通过")
        return True

    except Exception as e:
        print(f"\n✗ GAN可视化工具测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_gan_visualization()
    if success:
        print("\nGAN可视化工具测试完成!")
    else:
        print("\nGAN可视化工具测试失败!")