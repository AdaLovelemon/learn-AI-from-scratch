import math
import torch
from torch import nn
import torch.nn.functional as F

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


def rotate_half(x):
    """将输入的后一半维度旋转到前一半的负位置"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """
    通用 RoPE 应用函数
    q, k: (batch, n_heads, seq_len, d_k)
    cos, sin: (1, 1, seq_len, d_k)
    """
    # 确保 cos 和 sin 的维度与 q 匹配（截断到当前序列长度）
    seq_len = q.shape[2]
    cos = cos[:, :, :seq_len, :]
    sin = sin[:, :, :seq_len, :]

    # 旋转公式: q_rotated = (q * cos) + (rotate_half(q) * sin)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class MultiHeadAttention(nn.Module):
    """支持 RoPE 的多头注意力模块"""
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

    def forward(self, q, k, v, mask=None, rotary_emb=None):
        """
        rotary_emb: Tuple(cos, sin)
        """
        Q = self._split_heads(self.W_q(q))
        K = self._split_heads(self.W_k(k))
        V = self._split_heads(self.W_v(v))

        # 使用新的 apply_rotary_pos_emb 同时旋转 Q 和 K
        if rotary_emb is not None:
            cos, sin = rotary_emb
            Q, K = apply_rotary_pos_emb(Q, K, cos, sin)

        # 计算注意力
        attn_output, _ = scaled_dot_product_attention(Q, K, V, mask=mask)
        attn_output = self.dropout(attn_output)

        # 合并头并输出
        output = self._combine_heads(attn_output)
        output = self.W_o(output)
        return output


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

class GPTDecoderLayer(nn.Module):
    """仅包含自注意力 + 前馈网络的解码器层"""
    def __init__(self, d_model: int, n_heads: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None, rotary_emb=None):
        # 自注意力 + 残差（Pre-LN）
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x, x, x, mask, rotary_emb=rotary_emb)
        x = self.dropout1(x)
        x = residual + x

        # 前馈网络 + 残差
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = self.dropout2(x)
        x = residual + x
        return x


class GPTDecoder(nn.Module):
    """堆叠多层 GPTDecoderLayer"""
    def __init__(self, num_layers: int, d_model: int, n_heads: int,
                 d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            GPTDecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None, rotary_emb=None):
        for layer in self.layers:
            x = layer(x, mask, rotary_emb=rotary_emb)
        return self.norm(x)


class GPT(nn.Module):
    """
    GPT 实现：
    1. 使用 RoPE (Rotary Positional Embedding) 代替绝对位置编码
    2. 加入可学习的 Position Embedding (作为示例)
    3. 规范的权重初始化 (GPT-2 风格)
    4. Pre-LN 风格
    """
    def __init__(self, vocab_size: int, d_model: int = 256, n_heads: int = 8,
                 num_layers: int = 4, max_seq_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        
        self.decoder = GPTDecoder(num_layers, d_model, n_heads, dropout=dropout)
        self.lm_head = nn.Linear(d_model, vocab_size)

        # 动态生成 RoPE 缓存 (sin/cos)
        # 注意：RoPE 实际上作用在 head dimension (d_k) 上
        self.register_buffer("inv_freq", 1.0 / (10000**(torch.arange(0, self.d_k, 2).float() / self.d_k)))

        # 初始化权重
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """GPT-2 风格的权重初始化"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def get_rotary_emb(self, seq_len, device):
        """
        计算旋转位置编码的 cos 和 sin 缓存向量
        Args:
            seq_len: 当前输入的序列长度
            device: 张量所在设备
        Returns:
            cos, sin: 形状为 (1, 1, seq_len, d_k) 的旋转向量
        """
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, d_k/2)
        
        # 核心逻辑：这里为了配合 rotate_half 中的 chunk(2, dim=-1) 操作，
        # 我们需要构造一个对称的角度序列 [theta_0, ..., theta_{d_k/2-1}, theta_0, ..., theta_{d_k/2-1}]
        # 这样在 apply_rotary_pos_emb 中，每一对 (x1, x2) 都会乘以相同的旋转频率
        emb = torch.cat([freqs, freqs], dim=-1) # (seq_len, d_k)
        
        # 整理形状以适配多头注意力：(batch, n_heads, seq_len, d_k)
        cos = emb.cos().view(1, 1, seq_len, self.d_k) 
        sin = emb.sin().view(1, 1, seq_len, self.d_k) 
        return cos, sin

    def forward(self, input_ids, attention_mask=None):
        """
        input_ids: (batch, seq_len)
        attention_mask: (batch, seq_len), True 表示非 padding（可选）
        """
        batch_size, seq_len = input_ids.shape
        
        # 1. 词嵌入 + 可学习位置嵌入
        tok_x = self.token_emb(input_ids)
        # 生成 [0, 1, 2, ..., seq_len-1] 并映射到 embedding 层
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        pos_x = self.pos_emb(pos_ids)           # (1, seq_len, d_model)
        x = tok_x + pos_x

        # 2. 准备 RoPE (旋转位置编码)
        cos, sin = self.get_rotary_emb(seq_len, input_ids.device)

        # 3. 生成因果掩码（下三角，True 表示允许关注）
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=input_ids.device))
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)   # (1, 1, seq_len, seq_len)

        # 4. 合并 padding mask
        if attention_mask is not None:
            # attention_mask: (batch, seq_len) -> (batch, 1, 1, seq_len)
            padding_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            mask = padding_mask & causal_mask
        else:
            mask = causal_mask

        # 5. 解码器并传入 RoPE
        x = self.decoder(x, mask, (cos, sin))

        # 6. 输出层
        logits = self.lm_head(x)                # (batch, seq_len, vocab_size)
        return logits


def top_k_top_p_filtering(logits, top_k=0, top_p=0.0, filter_value=-float('Inf')):
    """抽取采样策略：Top-K 和 Nucleus (Top-P) 采样"""
    top_k = min(top_k, logits.size(-1))
    if top_k > 0:
        # 过滤掉不在 Top-K 列表中的 tokens
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # 移除累积概率超过 top_p 的 tokens
        sorted_indices_to_remove = cumulative_probs > top_p
        # 将第一个超过阈值的 token 也保留下来（Shift right）
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # 将需要移除的索引映射回原始 logits 的位置
        for i in range(logits.size(0)):
            indices_to_remove = sorted_indices[i][sorted_indices_to_remove[i]]
            logits[i][indices_to_remove] = filter_value
    return logits


@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens=50, temperature=1.0, top_k=50, top_p=0.9, eos_token_id=None):
    """
    改进后的生成函数：
    1. 支持 Temperature 缩放 (控制创造性)
    2. 支持 Top-K / Top-P (Nucleus) 过滤 (防止崩坏)
    3. 支持 Batch 生成
    """
    model.eval()
    generated = prompt_ids
    
    for _ in range(max_new_tokens):
        # GPT 输入长度通常有上限 (max_seq_len)
        input_ids = generated[:, -512:] 
        
        logits = model(input_ids)                        # (batch, seq_len, vocab_size)
        next_token_logits = logits[:, -1, :] / temperature
        
        # 采样过滤
        filtered_logits = top_k_top_p_filtering(next_token_logits.clone(), top_k=top_k, top_p=top_p)
        probs = F.softmax(filtered_logits, dim=-1)
        
        # 采样获取下一个 token
        next_token = torch.multinomial(probs, num_samples=1) # (batch, 1)
        
        generated = torch.cat([generated, next_token], dim=1)
        
        if eos_token_id is not None and (next_token == eos_token_id).all():
            break
            
    return generated


if __name__ == "__main__":
    # 测试代码
    vocab_size = 5000
    model = GPT(vocab_size=vocab_size)
    
    # 模拟输入 (batch_size=2, seq_len=5)
    dummy_input = torch.randint(0, vocab_size, (2, 5))
    output_logits = model(dummy_input)
    print(f"Forward pass output shape: {output_logits.shape}")
    
    # 生成测试
    prompt = torch.randint(0, vocab_size, (1, 10))
    generated_ids = generate(model, prompt, max_new_tokens=20, temperature=0.8, top_k=40)
    print(f"Generated sequence shape: {generated_ids.shape}")
    print(f"Tokens: {generated_ids[0].tolist()}")
