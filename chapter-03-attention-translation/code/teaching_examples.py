"""
第三章教学示例代码
包含：注意力机制、Transformer、ViT、自定义autograd.Function等
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

# ============================================================================
# 1. 注意力机制实现
# ============================================================================

def scaled_dot_product_attention(query, key, value, mask=None):
    """
    缩放点积注意力

    参数:
        query: [batch_size, seq_len, d_k]
        key: [batch_size, seq_len, d_k]
        value: [batch_size, seq_len, d_v]
        mask: 可选，[batch_size, seq_len, seq_len]

    返回:
        注意力输出和注意力权重
    """
    d_k = query.size(-1)

    # 计算注意力分数
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    # 应用掩码（如果提供）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    # 计算注意力权重
    attention_weights = F.softmax(scores, dim=-1)

    # 应用注意力权重到值上
    output = torch.matmul(attention_weights, value)

    return output, attention_weights

class MultiHeadAttention(nn.Module):
    """多头注意力机制"""

    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model必须能被num_heads整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 线性投影层
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def split_heads(self, x, batch_size):
        """将输入分割为多个头"""
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # [batch_size, num_heads, seq_len, d_k]

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        # 线性投影
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # 分割为多个头
        Q = self.split_heads(Q, batch_size)
        K = self.split_heads(K, batch_size)
        V = self.split_heads(V, batch_size)

        # 计算缩放点积注意力
        attention_output, attention_weights = scaled_dot_product_attention(
            Q, K, V, mask
        )

        # 拼接多个头
        attention_output = attention_output.transpose(1, 2).contiguous()
        attention_output = attention_output.view(
            batch_size, -1, self.d_model
        )

        # 最终线性投影
        output = self.W_o(attention_output)

        return output, attention_weights

def demo_attention():
    """演示注意力机制"""
    print("=" * 60)
    print("注意力机制演示")
    print("=" * 60)

    # 创建测试数据
    batch_size = 2
    seq_len = 5
    d_model = 12
    num_heads = 3

    # 随机输入
    query = torch.randn(batch_size, seq_len, d_model)
    key = torch.randn(batch_size, seq_len, d_model)
    value = torch.randn(batch_size, seq_len, d_model)

    # 创建掩码（下三角掩码，用于自回归任务）
    mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)
    mask = mask.expand(batch_size, num_heads, seq_len, seq_len)

    # 测试多头注意力
    mha = MultiHeadAttention(d_model, num_heads)
    output, weights = mha(query, key, value, mask)

    print(f"查询形状: {query.shape}")
    print(f"键形状: {key.shape}")
    print(f"值形状: {value.shape}")
    print(f"掩码形状: {mask.shape}")
    print(f"输出形状: {output.shape}")
    print(f"注意力权重形状: {weights.shape}")

    # 检查输出形状
    expected_shape = (batch_size, seq_len, d_model)
    if output.shape == expected_shape:
        print("✓ 注意力计算正确")
    else:
        print("✗ 注意力计算错误")

    return mha, output, weights

# ============================================================================
# 2. Transformer 组件
# ============================================================================

class PositionalEncoding(nn.Module):
    """Transformer位置编码"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()

        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return x

class FeedForward(nn.Module):
    """Transformer前馈网络"""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x

class TransformerEncoderLayer(nn.Module):
    """Transformer编码器层"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 自注意力子层
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = x + self.dropout(attn_output)
        x = self.norm1(x)

        # 前馈子层
        ff_output = self.feed_forward(x)
        x = x + self.dropout(ff_output)
        x = self.norm2(x)

        return x

def demo_transformer_components():
    """演示Transformer组件"""
    print("\n" + "=" * 60)
    print("Transformer组件演示")
    print("=" * 60)

    # 位置编码演示
    d_model = 16
    seq_len = 10
    batch_size = 2

    pe = PositionalEncoding(d_model)
    x = torch.randn(batch_size, seq_len, d_model)
    x_pe = pe(x)

    print(f"输入形状: {x.shape}")
    print(f"位置编码后形状: {x_pe.shape}")
    print(f"位置编码范围: {x_pe.min():.3f} ~ {x_pe.max():.3f}")

    # 前馈网络演示
    d_ff = 64
    ff = FeedForward(d_model, d_ff)
    x_ff = ff(x_pe)

    print(f"\n前馈网络输入形状: {x_pe.shape}")
    print(f"前馈网络输出形状: {x_ff.shape}")

    # 编码器层演示
    num_heads = 4
    encoder_layer = TransformerEncoderLayer(d_model, num_heads, d_ff)
    x_encoded = encoder_layer(x_pe)

    print(f"\n编码器层输入形状: {x_pe.shape}")
    print(f"编码器层输出形状: {x_encoded.shape}")

    return pe, ff, encoder_layer

# ============================================================================
# 3. Vision Transformer (ViT) 示例
# ============================================================================

class PatchEmbedding(nn.Module):
    """将图像分割为图像块并嵌入"""

    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        self.projection = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        # x: [batch_size, 3, img_size, img_size]
        x = self.projection(x)  # [batch_size, embed_dim, num_patches_h, num_patches_w]
        x = x.flatten(2)  # [batch_size, embed_dim, num_patches]
        x = x.transpose(1, 2)  # [batch_size, num_patches, embed_dim]
        return x

class VisionTransformer(nn.Module):
    """简化的Vision Transformer"""

    def __init__(self, img_size=224, patch_size=16, in_channels=3,
                 num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4.0):
        super().__init__()

        # 图像块嵌入
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # [CLS] token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        # Transformer编码器
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(embed_dim, num_heads, int(embed_dim * mlp_ratio))
            for _ in range(depth)
        ])

        # 层归一化和分类头
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        # 初始化
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        batch_size = x.size(0)

        # 图像块嵌入
        x = self.patch_embed(x)  # [batch_size, num_patches, embed_dim]

        # 添加[CLS] token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # [batch_size, num_patches+1, embed_dim]

        # 添加位置编码
        x = x + self.pos_embed

        # Transformer编码器
        for layer in self.encoder_layers:
            x = layer(x)

        # 取[CLS] token用于分类
        x = self.norm(x)
        cls_output = x[:, 0]  # [batch_size, embed_dim]

        # 分类头
        output = self.head(cls_output)

        return output

def demo_vit():
    """演示Vision Transformer"""
    print("\n" + "=" * 60)
    print("Vision Transformer演示")
    print("=" * 60)

    # 创建简化ViT模型（小尺寸）
    img_size = 32  # CIFAR-10尺寸
    patch_size = 8
    embed_dim = 192
    num_classes = 10

    vit = VisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        num_classes=num_classes,
        depth=4,  # 减少层数
        num_heads=4
    )

    print(f"模型参数量: {sum(p.numel() for p in vit.parameters()):,}")

    # 测试前向传播
    test_input = torch.randn(4, 3, img_size, img_size)  # batch_size=4
    output = vit(test_input)

    print(f"输入形状: {test_input.shape}")
    print(f"输出形状: {output.shape}")

    # 计算图像块数量
    num_patches = (img_size // patch_size) ** 2
    print(f"图像块数量: {num_patches}")
    print(f"每个图像块尺寸: {patch_size}x{patch_size}")

    return vit

# ============================================================================
# 4. 自定义 autograd.Function 示例
# ============================================================================

from torch.autograd import Function

class CustomSoftmax(Function):
    """自定义Softmax函数"""

    @staticmethod
    def forward(ctx, input):
        """
        前向传播

        参数:
            ctx: 上下文对象，用于保存反向传播所需信息
            input: 输入张量

        返回:
            输出张量
        """
        # 数值稳定的softmax
        input_max = torch.max(input, dim=-1, keepdim=True)[0]
        exp_input = torch.exp(input - input_max)
        output = exp_input / torch.sum(exp_input, dim=-1, keepdim=True)

        # 保存反向传播所需信息
        ctx.save_for_backward(output)

        return output

    @staticmethod
    def backward(ctx, grad_output):
        """
        反向传播

        参数:
            ctx: 上下文对象，包含保存的信息
            grad_output: 输出梯度

        返回:
            输入梯度
        """
        # 获取保存的输出
        output, = ctx.saved_tensors

        # 计算softmax的梯度
        grad_input = output * (grad_output - (output * grad_output).sum(dim=-1, keepdim=True))

        return grad_input

def custom_softmax(x):
    """使用自定义softmax函数"""
    return CustomSoftmax.apply(x)

def demo_custom_function():
    """演示自定义autograd.Function"""
    print("\n" + "=" * 60)
    print("自定义autograd.Function演示")
    print("=" * 60)

    # 创建测试数据
    x = torch.randn(3, 4, requires_grad=True)
    print(f"输入形状: {x.shape}")

    # 使用自定义softmax
    y_custom = custom_softmax(x)
    print(f"自定义softmax输出形状: {y_custom.shape}")

    # 使用PyTorch内置softmax
    y_torch = torch.softmax(x, dim=-1)

    # 比较输出
    output_diff = torch.abs(y_custom - y_torch).max().item()
    print(f"输出差异: {output_diff:.6f}")

    # 梯度检查
    y_custom.sum().backward()
    grad_custom = x.grad.clone()

    x.grad = None  # 重置梯度

    y_torch.sum().backward()
    grad_torch = x.grad.clone()

    # 比较梯度
    grad_diff = torch.abs(grad_custom - grad_torch).max().item()
    print(f"梯度差异: {grad_diff:.6f}")

    if output_diff < 1e-6 and grad_diff < 1e-6:
        print("✓ 自定义函数正确")
    else:
        print("✗ 自定义函数有误")

    return y_custom, y_torch

# ============================================================================
# 5. CUDA 编程示例（概念性）
# ============================================================================

def demo_cuda_concepts():
    """演示CUDA编程概念"""
    print("\n" + "=" * 60)
    print("CUDA编程概念演示")
    print("=" * 60)

    # 检查CUDA可用性
    cuda_available = torch.cuda.is_available()
    print(f"CUDA可用: {cuda_available}")

    if cuda_available:
        print(f"CUDA设备: {torch.cuda.get_device_name(0)}")
        print(f"CUDA版本: {torch.version.cuda}")

        # 演示简单的GPU计算
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()

        # GPU矩阵乘法
        z = torch.matmul(x, y)
        print(f"GPU矩阵乘法结果形状: {z.shape}")

        # 内存统计
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3  # GB
        print(f"已分配GPU内存: {allocated:.2f} GB")
        print(f"已保留GPU内存: {reserved:.2f} GB")
    else:
        print("警告: 未检测到CUDA设备，无法演示GPU计算")

    # All-Reduce概念解释
    print("\nAll-Reduce概念:")
    print("1. 每个设备有自己的张量")
    print("2. All-Reduce操作将所有设备的张量求和")
    print("3. 结果广播回所有设备")
    print("4. 关键优化: 使用树状或环状通信模式")

    # 伪代码示例
    print("\nAll-Reduce伪代码示例:")
    print("""
    # 假设有4个设备
    device0_tensor = [a0, b0, c0]
    device1_tensor = [a1, b1, c1]
    device2_tensor = [a2, b2, c2]
    device3_tensor = [a3, b3, c3]

    # All-Reduce后，所有设备得到:
    result = [a0+a1+a2+a3, b0+b1+b2+b3, c0+c1+c2+c3]
    """)

    return cuda_available

# ============================================================================
# 主函数
# ============================================================================

def main():
    """运行所有演示"""
    print("第三章教学示例")
    print()

    # 1. 注意力机制演示
    mha, attn_output, attn_weights = demo_attention()

    # 2. Transformer组件演示
    pe, ff, encoder_layer = demo_transformer_components()

    # 3. Vision Transformer演示
    vit = demo_vit()

    # 4. 自定义autograd.Function演示
    y_custom, y_torch = demo_custom_function()

    # 5. CUDA概念演示
    cuda_available = demo_cuda_concepts()

    print("\n" + "=" * 60)
    print("所有演示完成!")
    print("=" * 60)

    print(f"\n关键组件总结:")
    print(f"• 多头注意力: {mha}")
    print(f"• 位置编码: {pe}")
    print(f"• Vision Transformer: {vit}")
    print(f"• CUDA可用: {cuda_available}")

if __name__ == "__main__":
    main()