"""
Transformer模型组件和完整模型。
包含：注意力机制、位置编码、Transformer编码器/解码器层、完整Transformer模型。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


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
    """Transformer编码器层（使用标准注意力）"""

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


class TransformerDecoderLayer(nn.Module):
    """Transformer解码器层（使用标准注意力）"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        # 自注意力子层（带目标掩码）
        attn_output, _ = self.self_attn(x, x, x, tgt_mask)
        x = x + self.dropout(attn_output)
        x = self.norm1(x)

        # 交叉注意力子层
        cross_output, _ = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = x + self.dropout(cross_output)
        x = self.norm2(x)

        # 前馈子层
        ff_output = self.feed_forward(x)
        x = x + self.dropout(ff_output)
        x = self.norm3(x)

        return x


class Transformer(nn.Module):
    """完整的Transformer模型（编码器-解码器）"""

    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8,
                 num_encoder_layers=6, num_decoder_layers=6, d_ff=2048,
                 max_seq_len=5000, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size

        # 词嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)

        # 位置编码
        self.src_pos_encoding = PositionalEncoding(d_model, max_seq_len)
        self.tgt_pos_encoding = PositionalEncoding(d_model, max_seq_len)

        # 编码器层
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_encoder_layers)
        ])

        # 解码器层
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_decoder_layers)
        ])

        # 输出层
        self.output_layer = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, src, src_mask=None):
        """编码器前向传播"""
        # 词嵌入 + 位置编码
        x = self.src_embedding(src) * math.sqrt(self.d_model)
        x = self.src_pos_encoding(x)
        x = self.dropout(x)

        # 通过编码器层
        for layer in self.encoder_layers:
            x = layer(x, src_mask)

        return x

    def decode(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        """解码器前向传播"""
        # 词嵌入 + 位置编码
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.tgt_pos_encoding(x)
        x = self.dropout(x)

        # 通过解码器层
        for layer in self.decoder_layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)

        return x

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """完整的前向传播（用于训练）"""
        # 编码
        encoder_output = self.encode(src, src_mask)

        # 解码（训练时使用完整目标序列）
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)

        # 输出投影
        output = self.output_layer(decoder_output)

        return output

    def generate(self, src, src_mask=None, max_len=50, start_token=1, end_token=2):
        """生成序列（用于推理）"""
        batch_size = src.size(0)
        device = src.device

        # 编码源序列
        encoder_output = self.encode(src, src_mask)

        # 初始化目标序列（从起始token开始）
        tgt = torch.full((batch_size, 1), start_token, dtype=torch.long, device=device)

        for i in range(max_len - 1):
            # 创建目标掩码（下三角掩码）
            tgt_mask = torch.tril(torch.ones((i + 1, i + 1), device=device)).bool()
            tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0)

            # 解码
            decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)

            # 获取最后一个token的预测
            next_token_logits = self.output_layer(decoder_output[:, -1, :])
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            # 添加到序列
            tgt = torch.cat([tgt, next_token], dim=1)

            # 检查是否所有序列都生成了结束token
            if (next_token == end_token).all():
                break

        return tgt


def create_transformer(src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8,
                       num_encoder_layers=6, num_decoder_layers=6, d_ff=2048,
                       dropout=0.1):
    """创建Transformer模型"""
    return Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        d_ff=d_ff,
        dropout=dropout
    )


def test_transformer():
    """测试Transformer模块"""
    print("=" * 60)
    print("测试Transformer模型")
    print("=" * 60)

    try:
        # 创建小规模模型用于测试
        src_vocab_size = 1000
        tgt_vocab_size = 1000
        d_model = 64
        num_heads = 4
        num_encoder_layers = 2
        num_decoder_layers = 2

        model = create_transformer(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers
        )

        print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

        # 测试前向传播
        batch_size = 4
        src_len = 10
        tgt_len = 12

        src = torch.randint(0, src_vocab_size, (batch_size, src_len))
        tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_len))

        # 创建掩码
        src_mask = torch.ones((batch_size, 1, 1, src_len), dtype=torch.bool)
        tgt_mask = torch.tril(torch.ones((tgt_len, tgt_len))).bool()
        tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0)

        # 前向传播
        output = model(src, tgt[:, :-1], src_mask, tgt_mask[:, :, :tgt_len-1, :tgt_len-1])

        print(f"源序列形状: {src.shape}")
        print(f"目标序列形状: {tgt.shape}")
        print(f"模型输出形状: {output.shape}")

        # 测试生成
        with torch.no_grad():
            generated = model.generate(src, src_mask, max_len=15)
            print(f"生成序列形状: {generated.shape}")

        print("\n✓ Transformer模型测试通过")
        return True

    except Exception as e:
        print(f"\n✗ Transformer模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_transformer()
    if success:
        print("\nTransformer模块测试完成!")
    else:
        print("\nTransformer模块测试失败!")