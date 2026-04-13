import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ========================= 辅助函数 =========================

def scaled_dot_product_attention(q, k, v, mask=None):
    """缩放点积注意力"""
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        # mask 中 True 表示允许关注，False 表示屏蔽
        scores = scores.masked_fill(~mask.bool(), -1e9)
    attention_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attention_weights, v)
    return output, attention_weights


def create_padding_mask(seq, pad_token_id=0):
    """
    生成填充掩码
    seq: (batch_size, seq_len)
    返回: (batch_size, 1, 1, seq_len) 可用于广播
    """
    return (seq != pad_token_id).unsqueeze(1).unsqueeze(2)


def create_causal_mask(size, device='cpu'):
    """
    生成因果掩码（下三角）
    size: 序列长度
    返回: (1, size, size) 方便广播
    """
    mask = torch.triu(torch.ones(size, size, device=device), diagonal=1).bool()
    causal_mask = ~mask  # True 表示允许关注
    return causal_mask.unsqueeze(0)  # (1, size, size)


def combine_masks(padding_mask, causal_mask):
    """
    合并填充掩码和因果掩码
    padding_mask: (batch, 1, 1, seq_len_k) 或 None
    causal_mask: (1, seq_len_q, seq_len_k) 或 None
    返回: (batch, 1, seq_len_q, seq_len_k) 或 None
    """
    if padding_mask is None and causal_mask is None:
        return None
    if padding_mask is not None:
        # padding_mask 形状 (batch, 1, 1, seq_len_k)
        mask = padding_mask
        if causal_mask is not None:
            # causal_mask 形状 (1, seq_len_q, seq_len_k)
            # 扩展为 (batch, 1, seq_len_q, seq_len_k)
            causal_mask_expanded = causal_mask.unsqueeze(0)  # (1, 1, seq_len_q, seq_len_k)
            mask = mask & causal_mask_expanded  # (batch, 1, seq_len_q, seq_len_k)
    else:
        mask = causal_mask.unsqueeze(0)  # (1, 1, seq_len_q, seq_len_k)
    return mask


# ========================= 位置编码 =========================

class PositionalEncoding(nn.Module):
    """正余弦位置编码"""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


# ========================= 多头注意力 =========================

class MultiHeadAttention(nn.Module):
    """多头注意力模块"""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x):
        """将最后一维拆分为 (n_heads, d_k)，并转置为 (batch, n_heads, seq_len, d_k)"""
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.n_heads, self.d_k)
        return x.transpose(1, 2)  # (batch, n_heads, seq_len, d_k)

    def _combine_heads(self, x):
        """合并头，形状 (batch, seq_len, d_model)"""
        batch, n_heads, seq_len, d_k = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq_len, self.d_model)

    def forward(self, q, k, v, mask=None):
        """
        q, k, v: (batch, seq_len_q/k/v, d_model)
        mask: 可选，形状 (batch, 1, seq_len_q, seq_len_k) 或可广播的形状
        """
        # 线性变换并分头
        Q = self._split_heads(self.W_q(q))
        K = self._split_heads(self.W_k(k))
        V = self._split_heads(self.W_v(v))

        # 计算注意力
        attn_output, _ = scaled_dot_product_attention(Q, K, V, mask=mask)
        attn_output = self.dropout(attn_output)

        # 合并头并输出
        output = self._combine_heads(attn_output)
        output = self.W_o(output)
        return output


# ========================= 前馈层 =========================

class FeedForward(nn.Module):
    """前馈网络"""
    def __init__(self, d_model: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


# ========================= 编码器层 =========================

class EncoderLayer(nn.Module):
    """单个编码器层（Pre-LN 风格）"""
    def __init__(self, d_model: int, n_heads: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Pre-LN: 先归一化，再子层，然后残差
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x, x, x, mask)
        x = self.dropout1(x)
        x = residual + x

        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = self.dropout2(x)
        x = residual + x
        return x


# ========================= 解码器层 =========================

class DecoderLayer(nn.Module):
    """单个解码器层（Pre-LN 风格）"""
    def __init__(self, d_model: int, n_heads: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        # 自注意力（带因果掩码）
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x, x, x, tgt_mask)
        x = self.dropout1(x)
        x = residual + x

        # 交叉注意力（q 来自解码器，k/v 来自编码器）
        residual = x
        x = self.norm2(x)
        x = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = self.dropout2(x)
        x = residual + x

        # 前馈网络
        residual = x
        x = self.norm3(x)
        x = self.ffn(x)
        x = self.dropout3(x)
        x = residual + x
        return x


# ========================= 编码器 =========================

class Encoder(nn.Module):
    """编码器：由 N 个 EncoderLayer 堆叠"""
    def __init__(self, num_layers: int, d_model: int, n_heads: int,
                 d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


# ========================= 解码器 =========================

class Decoder(nn.Module):
    """解码器：由 N 个 DecoderLayer 堆叠"""
    def __init__(self, num_layers: int, d_model: int, n_heads: int,
                 d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)

# ======================== Embedding 嵌入层 =========================
class Embeddings(nn.Module):
    """词嵌入层"""
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x):
        # 这里乘上 sqrt(d_model) 是早期 Transformer 的一个 trick，目的是为了让嵌入向量的范数和位置编码的范数保持一致
        # 避免在训练初期位置编码占主导地位导致模型难以学习到有效的嵌入表示
        return self.embedding(x) * math.sqrt(self.d_model)

# ========================= Transformer 模型 =========================

class Transformer(nn.Module):
    """完整的 Transformer 模型（用于序列到序列任务）"""
    def __init__(self,
                 src_vocab_size: int,
                 tgt_vocab_size: int,
                 d_model: int = 512,
                 n_heads: int = 8,
                 num_encoder_layers: int = 6,
                 num_decoder_layers: int = 6,
                 d_ff: int = 2048,
                 max_seq_len: int = 5000,
                 dropout: float = 0.1,
                 pad_token_id: int = 0):
        super().__init__()
        self.d_model = d_model
        self.pad_token_id = pad_token_id

        # 嵌入层（共享或独立，考虑到做文本翻译任务，两种语言有很大的区别，这里分开）
        self.src_embedding = Embeddings(src_vocab_size, d_model)
        self.tgt_embedding = Embeddings(tgt_vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)    # 这里的代码设计是 PE 模块自己内部把加法做好了，其他地方可能是需要自己手动在此处完成与 PE 的相加

        self.encoder = Encoder(num_encoder_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(num_decoder_layers, d_model, n_heads, d_ff, dropout)

        self.output_proj = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)

        self._init_parameters()

    def _init_parameters(self):
        """参数初始化（Xavier 均匀分布）"""
        for p in self.parameters():
            if p.dim() > 1:
                # xavier 均匀分布是从 [-sqrt(6 / (fan_in + fan_out)), sqrt(6 / (fan_in + fan_out))] 之间均匀采样，其中 fan_in = 输入维度，fan_out = 输出维度
                # 对于嵌入层，它各个维度的取值范围是 [-sqrt(3/d_model), sqrt(3/d_model)]，明显小于位置编码的取值范围 [-1, 1]，在向量范数上看来，位置编码占了主导作用
                # 因此在早期的嵌入层设计中，会给嵌入向量乘上 sqrt(d_model) 来放大嵌入向量的范数，使其与位置编码的范数保持一致
                nn.init.xavier_uniform_(p)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        src: (batch, src_seq_len) 源语言 token ID
        tgt: (batch, tgt_seq_len) 目标语言 token ID（训练时使用，需要偏移）
        src_mask: 可选，源序列的掩码（通常为填充掩码）
        tgt_mask: 可选，目标序列的掩码（通常为因果掩码 + 填充掩码）
        """
        # 嵌入并添加位置编码
        src_emb = self.src_embedding(src)
        src_emb = self.pos_encoding(src_emb)
        src_emb = self.dropout(src_emb)

        tgt_emb = self.tgt_embedding(tgt)
        tgt_emb = self.pos_encoding(tgt_emb)
        tgt_emb = self.dropout(tgt_emb)

        # 编码器
        encoder_output = self.encoder(src_emb, src_mask)

        # 解码器
        decoder_output = self.decoder(tgt_emb, encoder_output, src_mask, tgt_mask)

        # 输出投影到目标词表
        logits = self.output_proj(decoder_output)  # (batch, tgt_seq_len, tgt_vocab_size)
        return logits

    def encode(self, src, src_mask=None):
        """仅编码（用于推理时复用编码器输出）"""
        src_emb = self.src_embedding(src)
        src_emb = self.pos_encoding(src_emb)
        src_emb = self.dropout(src_emb)
        return self.encoder(src_emb, src_mask)

    def decode(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        """单步解码（自回归生成时调用）"""
        tgt_emb = self.tgt_embedding(tgt)
        tgt_emb = self.pos_encoding(tgt_emb)
        tgt_emb = self.dropout(tgt_emb)
        return self.decoder(tgt_emb, encoder_output, src_mask, tgt_mask)

    def generate(self, src, start_token_id, end_token_id, max_len=100, device='cpu'):
        """
        自回归生成（简单示例，使用贪婪搜索）
        src: (batch, src_seq_len)
        返回: (batch, generated_seq_len)
        """
        batch_size = src.size(0)
        src_mask = create_padding_mask(src, self.pad_token_id).to(device)
        encoder_output = self.encode(src, src_mask)

        # 初始化解码器输入：只包含起始标记
        tgt = torch.full((batch_size, 1), start_token_id, dtype=torch.long, device=device)

        for _ in range(max_len):
            # 生成目标掩码（因果掩码 + 填充掩码）
            tgt_seq_len = tgt.size(1)
            causal_mask = create_causal_mask(tgt_seq_len, device)  # (1, tgt_len, tgt_len)
            # 填充掩码：tgt 中没有填充（假设起始标记和生成 token 都不含 pad）
            # 但为了统一接口，可以生成一个全 True 的掩码
            tgt_padding_mask = torch.ones(batch_size, tgt_seq_len, dtype=torch.bool, device=device)
            tgt_padding_mask = tgt_padding_mask.unsqueeze(1).unsqueeze(2)  # (batch,1,1,seq_len)
            combined_mask = combine_masks(tgt_padding_mask, causal_mask)

            logits = self.decode(tgt, encoder_output, src_mask, combined_mask)
            next_token_logits = logits[:, -1, :]  # 取最后一个位置的输出
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            # 拼接
            tgt = torch.cat([tgt, next_token], dim=1)

            # 如果所有序列都生成了结束标记，则停止
            if (next_token == end_token_id).all():
                break

        return tgt[:, 1:]  # 去掉起始标记


# ========================= 使用示例 =========================
if __name__ == "__main__":
    # 超参数
    src_vocab_size = 10000
    tgt_vocab_size = 10000
    d_model = 512
    n_heads = 8
    num_layers = 6
    d_ff = 2048
    batch_size = 2
    src_len = 10
    tgt_len = 8
    pad_id = 0

    # 随机生成数据
    src = torch.randint(1, src_vocab_size, (batch_size, src_len))
    tgt = torch.randint(1, tgt_vocab_size, (batch_size, tgt_len))
    # 添加一些 pad
    src[0, src_len//2:] = pad_id
    tgt[0, tgt_len//2:] = pad_id

    model = Transformer(src_vocab_size, tgt_vocab_size, d_model, n_heads,
                        num_layers, num_layers, d_ff, dropout=0.1, pad_token_id=pad_id)

    # 创建掩码
    src_mask = create_padding_mask(src, pad_id)      # (batch,1,1,src_len)
    tgt_padding_mask = create_padding_mask(tgt, pad_id)
    tgt_causal_mask = create_causal_mask(tgt_len, device='cpu')
    tgt_mask = combine_masks(tgt_padding_mask, tgt_causal_mask)

    logits = model(src, tgt, src_mask, tgt_mask)
    print("Logits shape:", logits.shape)  # (2, 8, 10000)

    # 测试生成
    model.eval()
    start_id = 1
    end_id = 2
    generated = model.generate(src, start_id, end_id, max_len=20)
    print("Generated sequence shape:", generated.shape)