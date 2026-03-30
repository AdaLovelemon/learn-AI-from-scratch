"""
分割结果可视化工具。
提供图像、标注、预测结果的可视化功能。
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision


def denormalize_image(image_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    反归一化图像张量

    参数:
        image_tensor: 归一化的图像张量 [C, H, W] 或 [B, C, H, W]
        mean: 均值列表
        std: 标准差列表

    返回:
        image_np: 反归一化的图像数组 [H, W, C]
    """
    if image_tensor.dim() == 4:
        # 批次维度
        image_tensor = image_tensor[0]

    # 转换为numpy数组
    image_np = image_tensor.numpy().transpose(1, 2, 0)

    # 反归一化
    image_np = image_np * np.array(std) + np.array(mean)
    image_np = np.clip(image_np, 0, 1)

    return image_np


def mask_to_color(mask, colormap=None):
    """
    将类别索引掩码转换为彩色图像

    参数:
        mask: 类别索引掩码 [H, W]
        colormap: 颜色映射列表，如果为None则使用VOC颜色

    返回:
        color_mask: 彩色掩码 [H, W, 3]
    """
    if colormap is None:
        # VOC颜色映射（21个类别）
        colormap = [
            [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128],
            [128, 0, 128], [0, 128, 128], [128, 128, 128], [64, 0, 0], [192, 0, 0],
            [64, 128, 0], [192, 128, 0], [64, 0, 128], [192, 0, 128], [64, 128, 128],
            [192, 128, 128], [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
            [0, 64, 128]
        ]

    if isinstance(mask, torch.Tensor):
        mask = mask.numpy()

    # 确保是整数类型
    mask = mask.astype(np.uint8)

    # 创建彩色图像
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for i in range(len(colormap)):
        color_mask[mask == i] = colormap[i]

    return color_mask


def visualize_sample(image, true_mask, pred_mask=None, class_names=None,
                     save_path=None, show=False):
    """
    可视化单个样本

    参数:
        image: 原始图像张量 [C, H, W]
        true_mask: 真实标注 [H, W]
        pred_mask: 预测标注 [H, W] (可选)
        class_names: 类别名称列表
        save_path: 保存路径
        show: 是否显示图像
    """
    # 确定子图数量
    n_cols = 3 if pred_mask is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4))

    # 反归一化图像
    image_np = denormalize_image(image)

    # 转换为彩色掩码
    true_color = mask_to_color(true_mask)

    # 显示原始图像
    axes[0].imshow(image_np)
    axes[0].set_title('原始图像')
    axes[0].axis('off')

    # 显示真实标注
    axes[1].imshow(true_color)
    axes[1].set_title('真实标注')
    axes[1].axis('off')

    # 显示预测标注（如果有）
    if pred_mask is not None:
        pred_color = mask_to_color(pred_mask)
        axes[2].imshow(pred_color)
        axes[2].set_title('预测标注')
        axes[2].axis('off')

        # 添加图例
        if class_names is not None:
            # 创建简化的颜色图例
            unique_classes = np.unique(true_mask)
            legend_elements = []

            for cls in unique_classes:
                if cls < len(class_names):
                    color = mask_to_color(np.array([[cls]]))[0, 0] / 255.0
                    legend_elements.append(
                        plt.Rectangle((0, 0), 1, 1, fc=color,
                                    label=class_names[cls])
                    )

            # 添加图例到最后一个子图
            axes[2].legend(handles=legend_elements, loc='upper left',
                         bbox_to_anchor=(1.05, 1), borderaxespad=0.)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"样本可视化已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def visualize_batch(images, true_masks, pred_masks=None, n_samples=4,
                    class_names=None, save_path=None, show=False):
    """
    可视化批次中的多个样本

    参数:
        images: 图像张量 [B, C, H, W]
        true_masks: 真实标注 [B, H, W]
        pred_masks: 预测标注 [B, H, W] (可选)
        n_samples: 显示的样本数量
        class_names: 类别名称列表
        save_path: 保存路径
        show: 是否显示图像
    """
    n_samples = min(n_samples, images.shape[0])
    n_cols = 3 if pred_masks is not None else 2

    fig, axes = plt.subplots(n_samples, n_cols, figsize=(5 * n_cols, 4 * n_samples))

    if n_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(n_samples):
        # 反归一化图像
        image_np = denormalize_image(images[i])

        # 转换为彩色掩码
        true_color = mask_to_color(true_masks[i])

        # 原始图像
        axes[i, 0].imshow(image_np)
        if i == 0:
            axes[i, 0].set_title('原始图像')
        axes[i, 0].axis('off')

        # 真实标注
        axes[i, 1].imshow(true_color)
        if i == 0:
            axes[i, 1].set_title('真实标注')
        axes[i, 1].axis('off')

        # 预测标注（如果有）
        if pred_masks is not None:
            pred_color = mask_to_color(pred_masks[i])
            axes[i, 2].imshow(pred_color)
            if i == 0:
                axes[i, 2].set_title('预测标注')
            axes[i, 2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"批次可视化已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_training_history(train_losses, train_ious=None,
                         val_losses=None, val_ious=None,
                         save_path=None, show=False):
    """
    绘制训练历史曲线

    参数:
        train_losses: 训练损失列表
        train_ious: 训练IoU列表，可选
        val_losses: 验证损失列表，可选
        val_ious: 验证IoU列表，可选
        save_path: 保存路径
        show: 是否显示图表
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    epochs = range(1, len(train_losses) + 1)

    # 训练损失
    ax = axes[0, 0]
    ax.plot(epochs, train_losses, 'b-', label='训练损失', linewidth=2)
    if val_losses is not None:
        ax.plot(epochs, val_losses, 'r-', label='验证损失', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('损失')
    ax.set_title('训练和验证损失')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # IoU
    ax = axes[0, 1]
    if train_ious is not None:
        ax.plot(epochs, train_ious, 'b-', label='训练IoU', linewidth=2)
    if val_ious is not None:
        ax.plot(epochs, val_ious, 'r-', label='验证IoU', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('IoU')
    ax.set_title('训练和验证IoU')
    if train_ious is not None or val_ious is not None:
        ax.legend()
    ax.grid(True, alpha=0.3)

    # 损失对数尺度
    ax = axes[1, 0]
    ax.semilogy(epochs, train_losses, 'b-', label='训练损失', linewidth=2)
    if val_losses is not None:
        ax.semilogy(epochs, val_losses, 'r-', label='验证损失', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('损失 (对数尺度)')
    ax.set_title('损失对数尺度')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # IoU差值
    ax = axes[1, 1]
    if train_ious is not None and val_ious is not None:
        diff = [train - val for train, val in zip(train_ious, val_ious)]
        ax.plot(epochs, diff, 'g-', label='训练-验证IoU差', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('IoU差值')
        ax.set_title('训练-验证IoU差')
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, '需要训练和验证IoU数据',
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


def plot_confusion_matrix(cm, class_names, save_path=None, show=False):
    """
    绘制混淆矩阵

    参数:
        cm: 混淆矩阵 (numpy array)
        class_names: 类别名称列表
        save_path: 保存路径
        show: 是否显示图表
    """
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(10, 8))

    # 使用热力图显示混淆矩阵
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, cbar_kws={'label': '样本数量'})

    ax.set_xlabel('预测标签')
    ax.set_ylabel('真实标签')
    ax.set_title('混淆矩阵')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"混淆矩阵已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def create_class_legend(class_names, colormap=None, save_path=None):
    """
    创建类别颜色图例

    参数:
        class_names: 类别名称列表
        colormap: 颜色映射列表
        save_path: 保存路径
    """
    if colormap is None:
        # 使用VOC颜色
        colormap = [
            [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128],
            [128, 0, 128], [0, 128, 128], [128, 128, 128], [64, 0, 0], [192, 0, 0],
            [64, 128, 0], [192, 128, 0], [64, 0, 128], [192, 0, 128], [64, 128, 128],
            [192, 128, 128], [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
            [0, 64, 128]
        ]

    n_classes = min(len(class_names), len(colormap))

    fig, ax = plt.subplots(figsize=(6, n_classes * 0.5))

    for i in range(n_classes):
        color = np.array(colormap[i]) / 255.0
        ax.add_patch(plt.Rectangle((0, i), 1, 1, fc=color))
        ax.text(1.2, i + 0.5, class_names[i], va='center', fontsize=10)

    ax.set_xlim(0, 10)
    ax.set_ylim(0, n_classes)
    ax.set_title('类别颜色图例')
    ax.axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"类别图例已保存到: {save_path}")

    plt.close()

    return fig


def test_visualization():
    """测试可视化工具"""
    print("=" * 60)
    print("测试分割可视化工具")
    print("=" * 60)

    try:
        # 创建模拟数据
        batch_size = 2
        height, width = 64, 64
        num_classes = 5

        # 模拟图像（归一化后的）
        images = torch.randn(batch_size, 3, height, width)
        # 模拟归一化
        images = (images - images.mean()) / images.std()

        # 模拟标注
        true_masks = torch.randint(0, num_classes, (batch_size, height, width))
        pred_masks = true_masks.clone()

        # 添加一些错误
        error_mask = torch.rand_like(pred_masks.float()) < 0.3
        pred_masks[error_mask] = torch.randint(0, num_classes, error_mask.sum().shape)

        # 类别名称
        class_names = [f'类别{i}' for i in range(num_classes)]

        print("1. 测试单个样本可视化...")
        visualize_sample(
            images[0], true_masks[0], pred_masks[0],
            class_names=class_names,
            save_path='test_sample.png' if False else None,
            show=False
        )

        print("2. 测试批次可视化...")
        visualize_batch(
            images, true_masks, pred_masks,
            n_samples=2,
            class_names=class_names,
            save_path='test_batch.png' if False else None,
            show=False
        )

        print("3. 测试训练历史可视化...")
        train_losses = np.exp(-np.linspace(0, 5, 10)) + np.random.randn(10) * 0.05
        val_losses = np.exp(-np.linspace(0, 5, 10)) + np.random.randn(10) * 0.03
        train_ious = 0.8 - 0.6 * np.exp(-np.linspace(0, 5, 10)) + np.random.randn(10) * 0.02
        val_ious = 0.75 - 0.55 * np.exp(-np.linspace(0, 5, 10)) + np.random.randn(10) * 0.03

        plot_training_history(
            train_losses, train_ious=train_ious,
            val_losses=val_losses, val_ious=val_ious,
            save_path='test_training_history.png' if False else None,
            show=False
        )

        print("4. 测试混淆矩阵可视化...")
        cm = np.random.randint(0, 100, (num_classes, num_classes))
        np.fill_diagonal(cm, np.random.randint(80, 100, num_classes))

        plot_confusion_matrix(
            cm, class_names,
            save_path='test_confusion_matrix.png' if False else None,
            show=False
        )

        print("5. 测试类别图例创建...")
        create_class_legend(
            class_names,
            save_path='test_class_legend.png' if False else None
        )

        # 清理
        plt.close('all')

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
        print("\n分割可视化工具测试完成!")
    else:
        print("\n分割可视化工具测试失败!")