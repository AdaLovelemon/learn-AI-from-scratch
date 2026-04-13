import torch
import math
import time

def flash_attention_forward(Q, K, V, block_size=64):
    """
    模拟 FlashAttention 的分块前向计算（不写出完整 S 矩阵）
    Q, K, V: (batch, seq_len, head_dim)
    返回: O (batch, seq_len, head_dim)
    """
    batch, N, d = Q.shape
    # 初始化输出 O 和用于在线 Softmax 的辅助变量
    O = torch.zeros_like(Q)
    # 每个样本每行的最大值和指数和
    m = torch.full((batch, N), -float('inf'), device=Q.device)   # 全局最大值
    l = torch.zeros((batch, N), device=Q.device)                 # 指数和
    
    # 按块遍历 K, V（列块）
    for i in range(0, N, block_size):
        k_block = K[:, i:i+block_size, :]   # (batch, block_size, d)
        v_block = V[:, i:i+block_size, :]
        # 计算当前块对所有行的分数（不分配完整矩阵，仅计算一个块）
        # Q 与 k_block 的点积，形状 (batch, N, block_size)
        scores = torch.matmul(Q, k_block.transpose(-2, -1)) / math.sqrt(d)
        # 当前块内的最大值
        m_block = scores.max(dim=-1, keepdim=True)[0]  # (batch, N, 1)
        # 更新全局最大值和指数和
        m_new = torch.maximum(m, m_block.squeeze(-1))
        # 对于每个样本的每行，需要计算修正因子
        # 原始公式：l_new = l * exp(m - m_new) + sum(exp(scores - m_new.unsqueeze(-1)))
        # 注意 m 是上一轮全局最大值，m_new 是新的全局最大值
        l = l * torch.exp(m - m_new) + (scores - m_new.unsqueeze(-1)).exp().sum(dim=-1)
        # 维护 O 的尺度对齐
        # O_new = O * exp(m - m_new) + exp(scores - m_new.unsqueeze(-1)) * v_block
        O = O * torch.exp(m - m_new).unsqueeze(-1) + torch.matmul((scores - m_new.unsqueeze(-1)).exp(), v_block)
        m = m_new
        # 当前块内的注意力权重已在上面计算并累加到 O
    
    # 最终归一化
    O = O / l.unsqueeze(-1)
    return O

def standard_attention(Q, K, V):
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(Q.size(-1))
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, V)

# 随机数据测试
torch.manual_seed(42)
batch, N, d = 4, 1024, 64
Q = torch.randn(batch, N, d)
K = torch.randn(batch, N, d)
V = torch.randn(batch, N, d)

# 预热
_ = standard_attention(Q, K, V)

# 测试 Standard Attention
start_std = time.time()
for _ in range(10):
    out_std = standard_attention(Q, K, V)
print(f"Standard Attention avg time: {(time.time() - start_std) / 10:.6f}s")


# 预热
_ = flash_attention_forward(Q, K, V, block_size=64)

# 测试 Flash Attention
start_flash = time.time()
for _ in range(10):
    out_flash = flash_attention_forward(Q, K, V, block_size=64)
print(f"Flash Attention (Python Sim) avg time: {(time.time() - start_flash) / 10:.6f}s")

print("Max diff:", (out_flash - out_std).abs().max().item())