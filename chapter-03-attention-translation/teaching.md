# 第三章：PyTorch 进阶与注意力机制、文本翻译任务

## 本章目标
理解现代大模型的核心组件——注意力机制，并动手实现。

## 注意力机制原理
### 自注意力（Self-Attention）
自注意力机制允许序列中的每个位置关注序列中的所有位置，从而捕捉长距离依赖关系。

#### 核心概念
1. **查询（Query, Q）**：当前关注的位置
2. **键（Key, K）**：被比较的位置
3. **值（Value, V）**：实际提取的信息

#### 计算过程
```
注意力分数 = Softmax(Q·K^T / √d_k)
输出 = 注意力分数 · V
```

#### 缩放点积注意力
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    scores = torch.matmul(query, key.transpose(-2, -1)) / (d_k ** 0.5)

    # 应用掩码（如果提供）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    # 计算注意力权重
    attention_weights = F.softmax(scores, dim=-1)

    # 应用注意力权重到值上
    output = torch.matmul(attention_weights, value)

    return output, attention_weights
```

### 交叉注意力（Cross-Attention）
交叉注意力允许一个序列关注另一个序列，常用于编码器-解码器结构中。

#### 与自注意力的区别
- **自注意力**：Q, K, V 来自同一序列
- **交叉注意力**：Q 来自解码器，K, V 来自编码器

## 多头注意力（Multi-Head Attention）
多头注意力将注意力机制并行执行多次，每个头学习不同的表示子空间。

### 实现步骤
1. **线性投影**：将 Q, K, V 投影到多个头
2. **缩放点积注意力**：每个头独立计算注意力
3. **拼接输出**：将多个头的输出拼接
4. **最终线性投影**：将拼接结果投影回原始维度

### 多头注意力实现
```python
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
```

## Transformer 架构
Transformer 是完全基于注意力机制的序列到序列模型，摒弃了循环和卷积结构。

### 核心组件
1. **位置编码（Positional Encoding）**：为输入序列添加位置信息
2. **多头注意力层**：捕捉序列内和序列间依赖
3. **前馈网络（Feed-Forward Network）**：每个位置独立处理
4. **层归一化（Layer Normalization）**：稳定训练
5. **残差连接（Residual Connection）**：缓解梯度消失

### Vision Transformer (ViT)
ViT 将图像分割为固定大小的图像块，将每个图像块视为一个序列元素，然后应用标准的 Transformer 编码器。

#### ViT 处理流程
1. **图像分块**：将图像分割为 N 个图像块
2. **线性投影**：将每个图像块投影到特征维度
3. **添加位置编码**：为每个图像块添加位置信息
4. **Transformer 编码器**：处理序列
5. **分类头**：使用 [CLS] 标记进行分类

## PyTorch 自动求导进阶
### torch.autograd.Function
`torch.autograd.Function` 允许用户自定义前向传播和反向传播函数，用于实现自定义算子。

#### 自定义算子示例
```python
import torch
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
        # 计算softmax
        exp_input = torch.exp(input - torch.max(input, dim=-1, keepdim=True)[0])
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

# 使用自定义算子
def custom_softmax(x):
    return CustomSoftmax.apply(x)
```

### 梯度检查
```python
# 梯度检查
x = torch.randn(3, 4, requires_grad=True)

# 使用自定义softmax
y_custom = custom_softmax(x)
y_custom.sum().backward()
grad_custom = x.grad.clone()

# 重置梯度
x.grad = None

# 使用PyTorch内置softmax
y_torch = torch.softmax(x, dim=-1)
y_torch.sum().backward()
grad_torch = x.grad.clone()

# 比较梯度
print(f"梯度差异: {torch.abs(grad_custom - grad_torch).max().item()}")
```

## CUDA 编程环境
### CUDA 基础
CUDA 是 NVIDIA 的并行计算平台和编程模型，允许开发者使用 GPU 进行通用计算。

#### 环境配置
1. **安装 CUDA Toolkit**：匹配 PyTorch 版本
2. **验证安装**：
   ```bash
   nvcc --version
   ```
3. **PyTorch CUDA 支持**：
   ```python
   import torch
   print(f"CUDA可用: {torch.cuda.is_available()}")
   print(f"CUDA版本: {torch.version.cuda}")
   ```

### 简单 CUDA 算子：All-Reduce
All-Reduce 是分布式训练中的关键操作，将所有设备的张量求和并广播回所有设备。

#### All-Reduce 原理
```
设备1: [a1, b1, c1]
设备2: [a2, b2, c2]
设备3: [a3, b3, c3]

All-Reduce 后所有设备得到: [a1+a2+a3, b1+b2+b3, c1+c2+c3]
```

#### CUDA 实现要点
1. **内核函数（Kernel）**：在 GPU 上执行的并行函数
2. **线程组织**：网格（Grid）、块（Block）、线程（Thread）
3. **内存管理**：全局内存、共享内存、寄存器
4. **同步**：确保所有线程完成计算

#### 简单 All-Reduce 示例（概念性）
```cpp
// CUDA内核函数示例（概念性代码）
__global__ void simple_all_reduce_kernel(float* data, int size) {
    // 使用共享内存进行块内归约
    extern __shared__ float shared_mem[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        shared_mem[tid] = data[idx];
    }
    __syncthreads();

    // 归约操作（简单示例）
    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) {
            shared_mem[tid] += shared_mem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        data[blockIdx.x] = shared_mem[0];
    }
}
```

## Vision Transformer (ViT) 实现要点
### 图像分块
```python
import torch
import torch.nn as nn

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
```

### 位置编码
```python
class PositionalEncoding(nn.Module):
    """标准Transformer位置编码"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-torch.log(torch.tensor(10000.0)) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return x
```

## 总结
本章深入讲解了注意力机制的原理和实现，包括自注意力、交叉注意力和多头注意力。同时介绍了 Transformer 架构及其在视觉任务中的应用（ViT）。此外，还涵盖了 PyTorch 自动求导进阶和 CUDA 编程基础，为后续实现高效的自定义算子打下基础。