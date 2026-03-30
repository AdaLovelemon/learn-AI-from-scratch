# 第三章练习：注意力机制与文本翻译

## 练习目标
1. 理解 FlashAttention 的原理和优势，能够实现简单的 FlashAttention 模块
2. 掌握 Transformer 模型在文本翻译任务中的应用
3. 能够将自定义的 FlashAttention 模块集成到 Transformer 模型中
4. 学会评估翻译模型的性能（BLEU 分数）

## 背景知识
### FlashAttention 简介
FlashAttention 是一种 IO 感知的注意力算法，通过重新组织计算顺序减少 GPU 内存访问，从而提高注意力计算的速度和内存效率。

#### 传统注意力的问题
1. **内存瓶颈**：需要存储大的注意力矩阵（O(N²)）
2. **重复内存访问**：多次读写 HBM（高带宽内存）
3. **计算效率低**：内存带宽成为瓶颈

#### FlashAttention 的优化
1. **平铺（Tiling）**：将注意力计算分块进行
2. **重计算（Recomputation）**：反向传播时重新计算注意力权重
3. **减少内存访问**：在 SRAM（共享内存）中进行更多计算

### 文本翻译任务
机器翻译是将一种语言的文本自动翻译成另一种语言的任务。Transformer 模型在机器翻译中取得了革命性的成功。

#### 数据集
- **WMT14 English-German**：标准的英德翻译数据集
- **格式**：平行语料，每行包含源语言和目标语言句子

#### 评估指标
- **BLEU（Bilingual Evaluation Understudy）**：基于 n-gram 重叠的自动评估指标
- **范围**：0-100，越高越好

## 练习任务
### 任务一：实现 FlashAttention 模块
你需要使用 CUDA 实现一个简单的 FlashAttention 模块，并用 `torch.autograd.Function` 包装。

#### 要求：
1. **实现平版注意力计算**：将 Q, K, V 分块计算注意力
2. **实现前向传播**：计算注意力输出
3. **实现反向传播**：计算梯度
4. **使用 torch.autograd.Function 包装**：使模块可以集成到 PyTorch 计算图中

#### 简化假设：
由于完整的 FlashAttention 实现较复杂，你可以实现一个简化版本：
- 使用较小的块大小
- 只实现基本的分块计算
- 可以忽略数值稳定性优化（如在线 softmax）

### 任务二：构建 Transformer 翻译模型
你需要构建一个完整的 Transformer 模型用于英德翻译任务。

#### 模型组件：
1. **词嵌入层**：将单词索引映射为向量
2. **位置编码**：为序列添加位置信息
3. **编码器**：多层 Transformer 编码器层
4. **解码器**：多层 Transformer 解码器层
5. **输出层**：线性层 + softmax

#### 特殊要求：
- 编码器使用标准的注意力机制
- **解码器必须使用你实现的 FlashAttention 模块**（用于自注意力部分）

### 任务三：训练与评估
1. 使用 WMT14 English-German 数据集训练翻译模型
2. 在验证集上评估模型性能
3. 计算 BLEU 分数

#### 训练要点：
- 使用交叉熵损失
- 使用学习率调度（如 Noam 调度器）
- 使用标签平滑（Label Smoothing）
- 使用束搜索（Beam Search）进行推理

### 任务四：测试代码验证
我们提供了测试代码框架，你需要确保你的实现能够通过以下测试：
1. **FlashAttention 模块测试**：验证前向传播和反向传播的正确性
2. **模型输出形状测试**：验证 Transformer 模型的输入输出形状
3. **BLEU 分数测试**：验证模型在测试集上的 BLEU 分数是否达到合理范围（预期 > 20）

## 代码框架
在 `code/exercise_starter.py` 中，我们提供了一个基础框架，你需要完成其中的缺失部分：

1. **FlashAttentionFunction 类**：继承 `torch.autograd.Function`，实现前向和反向传播
2. **FlashAttention 模块**：包装 FlashAttentionFunction，提供易用接口
3. **Transformer 模型类**：实现完整的 Transformer 编码器-解码器架构
4. **数据预处理函数**：实现文本数据的 tokenization 和批处理
5. **训练和评估函数**：实现训练循环和 BLEU 计算

## 预期结果
成功完成本练习后，你应该能够：
1. 理解 FlashAttention 的基本原理和实现方法
2. 实现一个可用的 FlashAttention 模块
3. 构建并训练一个 Transformer 翻译模型
4. 在英德翻译任务上达到 20+ 的 BLEU 分数
5. 掌握自定义 PyTorch 算子的开发流程

## 挑战任务（可选）
- 实现完整的 FlashAttention v2 优化
- 尝试不同的注意力变体（如线性注意力、稀疏注意力）
- 实现多 GPU 训练
- 尝试在图像分类任务（如 CIFAR-10）上使用 Vision Transformer 并集成 FlashAttention

## 注意事项
1. **CUDA 环境**：需要正确配置 CUDA 开发环境
2. **内存管理**：注意 GPU 内存使用，合理设置批大小
3. **数值稳定性**：注意力计算可能涉及大数值，注意使用稳定的 softmax 实现
4. **梯度检查**：使用 PyTorch 的梯度检查功能验证自定义算子的正确性
5. **性能测试**：比较 FlashAttention 与标准注意力的速度和内存使用

## 参考资料
- FlashAttention 论文：https://arxiv.org/abs/2205.14135
- Transformer 论文：https://arxiv.org/abs/1706.03762
- PyTorch 自定义函数文档：https://pytorch.org/docs/stable/notes/extending.html
- SacreBLEU 库：https://github.com/mjpost/sacrebleu