"""
注意力机制可视化工具。
包含注意力权重可视化、位置编码可视化等。
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List


def plot_attention_weights(attention_weights, tokens_x=None, tokens_y=None,
                          title="注意力权重", figsize=(10, 8),
                          cmap='viridis', save_path=None, show=False):
    """
    绘制注意力权重热力图

    参数:
        attention_weights: 注意力权重矩阵 [seq_len_x, seq_len_y] 或 [heads, seq_len_x, seq_len_y]
        tokens_x: X轴token标签
        tokens_y: Y轴token标签
        title: 图表标题
        figsize: 图表尺寸
        cmap: 颜色映射
        save_path: 保存路径
        show: 是否显示图表
    """
    if attention_weights.dim() == 3:
        # 多头注意力，取第一个头或平均
        num_heads = attention_weights.shape[0]
        if num_heads > 1:
            # 可以选择显示平均或第一个头
            attention_weights = attention_weights[0]
            title = f"{title} (头 1/{num_heads})"

    # 转换为numpy
    if isinstance(attention_weights, torch.Tensor):
        attention_weights = attention_weights.detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=figsize)

    # 绘制热力图
    im = ax.imshow(attention_weights, cmap=cmap, aspect='auto')
    plt.colorbar(im, ax=ax, label='注意力权重')

    # 设置坐标轴标签
    if tokens_x is not None:
        ax.set_xticks(range(len(tokens_x)))
        ax.set_xticklabels(tokens_x, rotation=45, ha='right')
    if tokens_y is not None:
        ax.set_yticks(range(len(tokens_y)))
        ax.set_yticklabels(tokens_y)

    ax.set_xlabel('键序列')
    ax.set_ylabel('查询序列')
    ax.set_title(title)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"注意力权重图已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_multihead_attention(attention_weights, tokens_x=None, tokens_y=None,
                            n_cols=4, figsize=(16, 10), cmap='viridis',
                            save_path=None, show=False):
    """
    绘制多头注意力的所有头

    参数:
        attention_weights: 多头注意力权重 [num_heads, seq_len_x, seq_len_y]
        tokens_x: X轴token标签
        tokens_y: Y轴token标签
        n_cols: 每行列数
        figsize: 图表尺寸
        cmap: 颜色映射
        save_path: 保存路径
        show: 是否显示图表
    """
    num_heads = attention_weights.shape[0]
    n_rows = math.ceil(num_heads / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if num_heads == 1:
        axes = np.array([axes])

    # 展平axes数组以便迭代
    axes_flat = axes.ravel()

    for i in range(num_heads):
        ax = axes_flat[i]
        head_weights = attention_weights[i]

        if isinstance(head_weights, torch.Tensor):
            head_weights = head_weights.detach().cpu().numpy()

        im = ax.imshow(head_weights, cmap=cmap, aspect='auto')
        ax.set_title(f'头 {i+1}')

        # 只在第一行和第一列设置标签
        if i >= num_heads - n_cols and tokens_x is not None:
            ax.set_xticks(range(len(tokens_x)))
            ax.set_xticklabels(tokens_x, rotation=45, ha='right')
            ax.set_xlabel('键序列')
        else:
            ax.set_xticks([])

        if i % n_cols == 0 and tokens_y is not None:
            ax.set_yticks(range(len(tokens_y)))
            ax.set_yticklabels(tokens_y)
            ax.set_ylabel('查询序列')
        else:
            ax.set_yticks([])

    # 隐藏多余的子图
    for i in range(num_heads, len(axes_flat)):
        axes_flat[i].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"多头注意力图已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_positional_encoding(pe_matrix, figsize=(12, 8), save_path=None, show=False):
    """
    绘制位置编码矩阵

    参数:
        pe_matrix: 位置编码矩阵 [seq_len, d_model]
        figsize: 图表尺寸
        save_path: 保存路径
        show: 是否显示图表
    """
    if isinstance(pe_matrix, torch.Tensor):
        pe_matrix = pe_matrix.detach().cpu().numpy()

    seq_len, d_model = pe_matrix.shape

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # 1. 完整热力图
    ax = axes[0, 0]
    im = ax.imshow(pe_matrix.T, cmap='RdBu', aspect='auto')
    plt.colorbar(im, ax=ax)
    ax.set_xlabel('位置')
    ax.set_ylabel('维度')
    ax.set_title('位置编码矩阵')

    # 2. 前几个维度的正弦波
    ax = axes[0, 1]
    n_dims_to_plot = min(8, d_model)
    for i in range(n_dims_to_plot):
        ax.plot(pe_matrix[:, i], label=f'维度 {i}')
    ax.set_xlabel('位置')
    ax.set_ylabel('编码值')
    ax.set_title('前几个维度的正弦波')
    ax.legend(loc='upper right', fontsize='small')
    ax.grid(True, alpha=0.3)

    # 3. 前几个位置的值
    ax = axes[1, 0]
    n_positions_to_plot = min(10, seq_len)
    positions = np.arange(n_positions_to_plot)
    dims = np.arange(d_model)
    X, Y = np.meshgrid(positions, dims)
    Z = pe_matrix[:n_positions_to_plot, :].T

    im = ax.pcolormesh(X, Y, Z, cmap='RdBu', shading='auto')
    plt.colorbar(im, ax=ax)
    ax.set_xlabel('位置')
    ax.set_ylabel('维度')
    ax.set_title('前几个位置的值')

    # 4. 统计信息
    ax = axes[1, 1]
    ax.axis('off')
    stats_text = (
        f'序列长度: {seq_len}\n'
        f'维度: {d_model}\n'
        f'最小值: {pe_matrix.min():.3f}\n'
        f'最大值: {pe_matrix.max():.3f}\n'
        f'平均值: {pe_matrix.mean():.3f}\n'
        f'标准差: {pe_matrix.std():.3f}'
    )
    ax.text(0.1, 0.5, stats_text, fontsize=10,
            verticalalignment='center', transform=ax.transAxes)
    ax.set_title('统计信息')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"位置编码图已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_translation_examples(src_sequences, tgt_sequences, pred_sequences,
                             src_vocab=None, tgt_vocab=None,
                             n_examples=3, figsize=(15, 10),
                             save_path=None, show=False):
    """
    绘制翻译示例对比

    参数:
        src_sequences: 源序列列表（token或文本）
        tgt_sequences: 目标序列列表
        pred_sequences: 预测序列列表
        src_vocab: 源语言词汇表（如果输入是token）
        tgt_vocab: 目标语言词汇表
        n_examples: 显示的示例数量
        figsize: 图表尺寸
        save_path: 保存路径
        show: 是否显示图表
    """
    n_examples = min(n_examples, len(src_sequences))

    fig, axes = plt.subplots(n_examples, 1, figsize=figsize)
    if n_examples == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        if i >= n_examples:
            break

        # 解码序列（如果提供了词汇表）
        if src_vocab is not None and isinstance(src_sequences[i][0], (int, np.integer)):
            src_text = src_vocab.decode(src_sequences[i], remove_special_tokens=True)
        else:
            src_text = src_sequences[i]

        if tgt_vocab is not None and isinstance(tgt_sequences[i][0], (int, np.integer)):
            tgt_text = tgt_vocab.decode(tgt_sequences[i], remove_special_tokens=True)
        else:
            tgt_text = tgt_sequences[i]

        if tgt_vocab is not None and isinstance(pred_sequences[i][0], (int, np.integer)):
            pred_text = tgt_vocab.decode(pred_sequences[i], remove_special_tokens=True)
        else:
            pred_text = pred_sequences[i]

        # 创建对比文本
        comparison_text = (
            f'源序列 ({len(src_text.split())}词):\n{src_text[:200]}...\n\n'
            f'目标序列 ({len(tgt_text.split())}词):\n{tgt_text[:200]}...\n\n'
            f'预测序列 ({len(pred_text.split())}词):\n{pred_text[:200]}...'
        )

        ax.text(0.02, 0.98, comparison_text, fontsize=10,
                verticalalignment='top', transform=ax.transAxes,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax.set_title(f'翻译示例 {i+1}')
        ax.axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"翻译示例图已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_training_history(train_losses, train_bleus=None,
                         val_losses=None, val_bleus=None,
                         save_path=None, show=False):
    """
    绘制训练历史曲线

    参数:
        train_losses: 训练损失列表
        train_bleus: 训练BLEU分数列表，可选
        val_losses: 验证损失列表，可选
        val_bleus: 验证BLEU分数列表，可选
        save_path: 保存路径
        show: 是否显示图表
    """
    epochs = range(1, len(train_losses) + 1)

    # 确定子图数量
    n_plots = 1
    if train_bleus is not None or val_bleus is not None:
        n_plots = 2

    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    # 损失曲线
    ax = axes[0]
    ax.plot(epochs, train_losses, 'b-', label='训练损失', linewidth=2)
    if val_losses is not None:
        ax.plot(epochs, val_losses, 'r-', label='验证损失', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('损失')
    ax.set_title('训练和验证损失')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # BLEU曲线（如果有）
    if n_plots > 1:
        ax = axes[1]
        if train_bleus is not None:
            ax.plot(epochs, train_bleus, 'b-', label='训练BLEU', linewidth=2)
        if val_bleus is not None:
            ax.plot(epochs, val_bleus, 'r-', label='验证BLEU', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('BLEU分数')
        ax.set_title('训练和验证BLEU分数')
        if train_bleus is not None or val_bleus is not None:
            ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练历史图已保存到: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def visualize_attention_patterns(model, src_sequence, tgt_sequence=None,
                                src_vocab=None, tgt_vocab=None,
                                layer_idx=0, head_idx=0,
                                save_path=None, show=False):
    """
    可视化模型中的注意力模式

    参数:
        model: Transformer模型
        src_sequence: 源序列（token或文本）
        tgt_sequence: 目标序列（可选，用于编码器-解码器注意力）
        src_vocab: 源语言词汇表
        tgt_vocab: 目标语言词汇表
        layer_idx: 层索引
        head_idx: 头索引
        save_path: 保存路径
        show: 是否显示图表
    """
    model.eval()

    # 准备输入
    if isinstance(src_sequence, str) and src_vocab is not None:
        src_tokens = src_vocab.encode(src_sequence, max_len=100)
        src_tensor = torch.tensor(src_tokens, dtype=torch.long).unsqueeze(0)
    else:
        src_tensor = torch.tensor(src_sequence, dtype=torch.long).unsqueeze(0)

    device = next(model.parameters()).device
    src_tensor = src_tensor.to(device)

    # 获取注意力权重（需要模型支持返回注意力）
    with torch.no_grad():
        if tgt_sequence is None:
            # 自注意力
            output = model.encode(src_tensor, return_attentions=True)
            if isinstance(output, tuple):
                encoder_output, attentions = output
            else:
                print("模型不支持返回注意力权重")
                return None
        else:
            # 编码器-解码器注意力
            if isinstance(tgt_sequence, str) and tgt_vocab is not None:
                tgt_tokens = tgt_vocab.encode(tgt_sequence, max_len=100)
                tgt_tensor = torch.tensor(tgt_tokens, dtype=torch.long).unsqueeze(0)
            else:
                tgt_tensor = torch.tensor(tgt_sequence, dtype=torch.long).unsqueeze(0)

            tgt_tensor = tgt_tensor.to(device)
            output = model(src_tensor, tgt_tensor, return_attentions=True)

            if isinstance(output, tuple):
                _, attentions = output
            else:
                print("模型不支持返回注意力权重")
                return None

    # 提取特定层和头的注意力权重
    if attentions is None or len(attentions) == 0:
        print("未获取到注意力权重")
        return None

    # 假设attentions是列表，每个元素是层的注意力权重
    if layer_idx < len(attentions):
        layer_attentions = attentions[layer_idx]
        if layer_attentions.dim() == 4:  # [batch, heads, seq_len, seq_len]
            if head_idx < layer_attentions.shape[1]:
                attention_weights = layer_attentions[0, head_idx]
            else:
                print(f"头索引 {head_idx} 超出范围")
                return None
        else:
            print(f"意外的注意力权重形状: {layer_attentions.shape}")
            return None
    else:
        print(f"层索引 {layer_idx} 超出范围")
        return None

    # 准备token标签
    if src_vocab is not None:
        src_tokens = src_vocab.decode(src_tensor[0].cpu().numpy(), remove_special_tokens=False).split()
    else:
        src_tokens = [str(i) for i in src_tensor[0].cpu().numpy()]

    # 绘制注意力权重
    fig = plot_attention_weights(
        attention_weights,
        tokens_x=src_tokens,
        tokens_y=src_tokens,
        title=f'层 {layer_idx+1} - 头 {head_idx+1} 注意力权重',
        save_path=save_path,
        show=show
    )

    return fig


def test_visualization():
    """测试可视化工具"""
    print("=" * 60)
    print("测试注意力可视化工具")
    print("=" * 60)

    try:
        # 创建测试数据
        print("1. 创建测试数据...")
        seq_len = 10
        d_model = 16
        num_heads = 4

        # 模拟注意力权重
        attention_weights = torch.randn(num_heads, seq_len, seq_len)
        attention_weights = F.softmax(attention_weights, dim=-1)

        # 模拟位置编码
        pe = torch.zeros(seq_len, d_model)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 模拟token
        tokens = [f'token_{i}' for i in range(seq_len)]

        # 测试注意力权重可视化
        print("2. 测试注意力权重可视化...")
        fig1 = plot_attention_weights(
            attention_weights[0],
            tokens_x=tokens,
            tokens_y=tokens,
            title="测试注意力权重",
            show=False
        )
        plt.close(fig1)

        # 测试多头注意力可视化
        print("3. 测试多头注意力可视化...")
        fig2 = plot_multihead_attention(
            attention_weights,
            tokens_x=tokens,
            tokens_y=tokens,
            n_cols=2,
            show=False
        )
        plt.close(fig2)

        # 测试位置编码可视化
        print("4. 测试位置编码可视化...")
        fig3 = plot_positional_encoding(pe, show=False)
        plt.close(fig3)

        # 测试训练历史可视化
        print("5. 测试训练历史可视化...")
        train_losses = np.exp(-np.linspace(0, 5, 10)) + np.random.randn(10) * 0.05
        val_losses = np.exp(-np.linspace(0, 5, 10)) + np.random.randn(10) * 0.03
        train_bleus = 0.8 - 0.6 * np.exp(-np.linspace(0, 5, 10)) + np.random.randn(10) * 0.02
        val_bleus = 0.75 - 0.55 * np.exp(-np.linspace(0, 5, 10)) + np.random.randn(10) * 0.03

        fig4 = plot_training_history(
            train_losses, train_bleus=train_bleus,
            val_losses=val_losses, val_bleus=val_bleus,
            show=False
        )
        plt.close(fig4)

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
        print("\n注意力可视化工具测试完成!")
    else:
        print("\n注意力可视化工具测试失败!")