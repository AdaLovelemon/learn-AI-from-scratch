"""
第三章练习：注意力机制与文本翻译
基础代码框架，你需要完成标有 TODO 的部分
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import math
import numpy as np
from typing import Optional, Tuple

# ============================================================================
# 1. FlashAttention 实现
# ============================================================================

class FlashAttentionFunction(Function):
    """
    FlashAttention 自定义函数
    使用 torch.autograd.Function 实现
    """

    @staticmethod
    def forward(ctx, query, key, value, block_size=64):
        """
        前向传播

        参数:
            ctx: 上下文对象
            query: [batch_size, seq_len, d_model]
            key: [batch_size, seq_len, d_model]
            value: [batch_size, seq_len, d_model]
            block_size: 分块大小

        返回:
            output: 注意力输出
        """
        # TODO: 实现 FlashAttention 前向传播
        # 提示:
        # 1. 将 Q, K, V 分块
        # 2. 逐块计算注意力
        # 3. 使用在线 softmax 技术
        # 4. 保存反向传播所需信息

        # 简化实现（仅用于框架，需要替换）
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        attention_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, value)

        # 保存信息用于反向传播
        ctx.save_for_backward(query, key, value, attention_weights)
        ctx.block_size = block_size

        return output

    @staticmethod
    def backward(ctx, grad_output):
        """
        反向传播

        参数:
            ctx: 上下文对象
            grad_output: 输出梯度

        返回:
            grad_query, grad_key, grad_value: 输入梯度
        """
        # TODO: 实现 FlashAttention 反向传播
        # 提示:
        # 1. 从 ctx 中获取保存的张量
        # 2. 重新计算或使用保存的注意力权重
        # 3. 计算 Q, K, V 的梯度

        # 简化实现（仅用于框架，需要替换）
        query, key, value, attention_weights = ctx.saved_tensors

        # 计算梯度
        grad_attention = torch.matmul(grad_output, value.transpose(-2, -1))
        grad_weights = attention_weights * (grad_attention - (attention_weights * grad_attention).sum(dim=-1, keepdim=True))

        d_k = query.size(-1)
        grad_query = torch.matmul(grad_weights, key) / math.sqrt(d_k)
        grad_key = torch.matmul(grad_weights.transpose(-2, -1), query) / math.sqrt(d_k)
        grad_value = torch.matmul(attention_weights.transpose(-2, -1), grad_output)

        return grad_query, grad_key, grad_value, None

class FlashAttention(nn.Module):
    """FlashAttention 模块"""

    def __init__(self, d_model, num_heads, block_size=64):
        super().__init__()
        assert d_model % num_heads == 0, "d_model必须能被num_heads整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.block_size = block_size

        # 线性投影层
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def split_heads(self, x, batch_size):
        """将输入分割为多个头"""
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # [batch_size, num_heads, seq_len, d_k]

    def combine_heads(self, x, batch_size):
        """将多个头合并"""
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, -1, self.d_model)
        return x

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

        # 应用 FlashAttention
        # TODO: 使用 FlashAttentionFunction 计算注意力
        # 注意: 需要处理掩码（如果提供）
        attention_output = FlashAttentionFunction.apply(
            Q, K, V, self.block_size
        )

        # 合并多个头
        attention_output = self.combine_heads(attention_output, batch_size)

        # 最终线性投影
        output = self.W_o(attention_output)

        return output

# ============================================================================
# 2. Transformer 模型组件
# ============================================================================

class PositionalEncoding(nn.Module):
    """位置编码"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        # TODO: 实现位置编码
        pass

    def forward(self, x):
        # TODO: 添加位置编码
        pass

class TransformerEncoderLayer(nn.Module):
    """Transformer编码器层（使用标准注意力）"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        # TODO: 实现编码器层
        # 包含: 自注意力、前馈网络、层归一化、残差连接
        pass

    def forward(self, x, mask=None):
        # TODO: 实现前向传播
        pass

class TransformerDecoderLayer(nn.Module):
    """Transformer解码器层（使用FlashAttention）"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        # TODO: 实现解码器层
        # 包含:
        # 1. 自注意力（使用FlashAttention）
        # 2. 交叉注意力（标准注意力）
        # 3. 前馈网络
        # 4. 层归一化和残差连接
        pass

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        # TODO: 实现前向传播
        pass

# ============================================================================
# 3. Transformer 模型
# ============================================================================

class Transformer(nn.Module):
    """完整的Transformer模型（编码器-解码器）"""

    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8,
                 num_encoder_layers=6, num_decoder_layers=6, d_ff=2048,
                 max_seq_len=5000, dropout=0.1):
        super().__init__()

        # TODO: 实现模型初始化
        # 包含:
        # 1. 词嵌入层（源语言和目标语言）
        # 2. 位置编码
        # 3. 编码器层（多层）
        # 4. 解码器层（多层）
        # 5. 输出线性层

        pass

    def encode(self, src, src_mask):
        # TODO: 实现编码器
        pass

    def decode(self, tgt, encoder_output, src_mask, tgt_mask):
        # TODO: 实现解码器
        pass

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        # TODO: 实现完整的前向传播
        pass

    def generate(self, src, src_mask, max_len=50, start_token=2, end_token=3):
        # TODO: 实现生成（推理）函数
        # 使用束搜索（beam search）
        pass

# ============================================================================
# 4. 数据预处理
# ============================================================================

class Vocabulary:
    """词汇表管理"""

    def __init__(self):
        self.word2idx = {'<pad>': 0, '<sos>': 1, '<eos>': 2, '<unk>': 3}
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.next_idx = 4

    def add_word(self, word):
        if word not in self.word2idx:
            self.word2idx[word] = self.next_idx
            self.idx2word[self.next_idx] = word
            self.next_idx += 1
        return self.word2idx[word]

    def __len__(self):
        return len(self.word2idx)

def build_vocabulary(texts, max_vocab_size=50000):
    """构建词汇表"""
    # TODO: 实现词汇表构建
    pass

def tokenize_text(text, vocabulary, max_len=100):
    """将文本转换为token序列"""
    # TODO: 实现tokenization
    pass

def create_mask(src, tgt, pad_token=0):
    """创建注意力掩码"""
    # TODO: 创建源掩码和目标掩码
    pass

# ============================================================================
# 5. 训练和评估
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, device, clip_grad=1.0):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0

    for batch_idx, (src, tgt) in enumerate(dataloader):
        src = src.to(device)
        tgt = tgt.to(device)

        # TODO: 实现训练步骤
        # 包含: 前向传播、损失计算、反向传播、梯度裁剪

        if batch_idx % 100 == 0:
            print(f'训练进度: [{batch_idx}/{len(dataloader)}] - 损失: {loss.item():.4f}')

    avg_loss = total_loss / len(dataloader)
    return avg_loss

def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for src, tgt in dataloader:
            src = src.to(device)
            tgt = tgt.to(device)

            # TODO: 实现评估步骤

    avg_loss = total_loss / len(dataloader)
    return avg_loss

def calculate_bleu(references, hypotheses):
    """计算BLEU分数"""
    # TODO: 实现BLEU计算
    # 可以使用 sacrebleu 库
    pass

# ============================================================================
# 6. 测试函数
# ============================================================================

def test_flash_attention():
    """测试FlashAttention模块"""
    print("测试FlashAttention...")

    batch_size = 2
    seq_len = 32
    d_model = 64
    num_heads = 4

    # 创建测试数据
    query = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
    key = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
    value = torch.randn(batch_size, seq_len, d_model, requires_grad=True)

    # 创建FlashAttention模块
    flash_attn = FlashAttention(d_model, num_heads)

    # 前向传播
    output = flash_attn(query, key, value)
    print(f"输入形状: {query.shape}")
    print(f"输出形状: {output.shape}")

    # 梯度检查
    output.sum().backward()
    print("梯度计算完成")

    return flash_attn

def test_transformer_model():
    """测试Transformer模型"""
    print("\n测试Transformer模型...")

    src_vocab_size = 10000
    tgt_vocab_size = 10000
    d_model = 512

    # 创建模型
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model
    )

    # 测试前向传播
    batch_size = 4
    src_len = 20
    tgt_len = 25

    src = torch.randint(0, src_vocab_size, (batch_size, src_len))
    tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_len))

    output = model(src, tgt[:, :-1])  # 训练时目标输入右移
    print(f"源序列形状: {src.shape}")
    print(f"目标序列形状: {tgt.shape}")
    print(f"模型输出形状: {output.shape}")

    return model

# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数"""
    print("=" * 60)
    print("注意力机制与文本翻译练习")
    print("=" * 60)

    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 测试FlashAttention
    print("\n1. 测试FlashAttention模块...")
    try:
        flash_attn = test_flash_attention()
        print("✓ FlashAttention测试通过")
    except Exception as e:
        print(f"✗ FlashAttention测试失败: {e}")

    # 测试Transformer模型
    print("\n2. 测试Transformer模型...")
    try:
        transformer = test_transformer_model()
        print("✓ Transformer模型测试通过")
    except Exception as e:
        print(f"✗ Transformer模型测试失败: {e}")

    # 数据加载演示
    print("\n3. 数据加载演示...")
    print("注意: 需要下载WMT14 English-German数据集")
    print("数据集地址: https://www.statmt.org/wmt14/translation-task.html")

    # 训练配置
    print("\n4. 训练配置...")
    print("• 批大小: 32")
    print("• 学习率: 0.0001")
    print("• 编码器层: 6")
    print("• 解码器层: 6")
    print("• 隐藏维度: 512")
    print("• 注意力头数: 8")

    print("\n练习框架已就绪!")
    print("请完成所有TODO部分，实现完整的翻译模型。")

if __name__ == "__main__":
    main()