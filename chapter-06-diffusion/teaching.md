# 第六章：扩散模型

## 概述
扩散模型（Diffusion Models）是一类强大的生成模型，通过模拟数据分布逐渐扩散到噪声分布，再学习反向的去噪过程来生成新样本。本章将介绍扩散模型的基本原理、实现方法和应用。

## 学习目标
1. 理解扩散模型的基本原理和前向/反向过程
2. 掌握DDPM（Denoising Diffusion Probabilistic Models）的实现
3. 了解Score-based models和SDE视角
4. 实现扩散模型训练和采样
5. 应用扩散模型进行图像生成

## 理论基础

### 1. 扩散过程
扩散模型包含两个过程：
- **前向过程（扩散过程）**：逐渐向数据添加高斯噪声，将数据分布转化为标准正态分布
- **反向过程（生成过程）**：学习从噪声中逐步去噪，恢复数据分布

### 2. DDPM模型
Denoising Diffusion Probabilistic Models (DDPM) 的核心思想：
- 前向过程：$q(x_t|x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t}x_{t-1}, \beta_t I)$
- 反向过程：$p_\theta(x_{t-1}|x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, t), \Sigma_\theta(x_t, t))$
- 训练目标：最小化去噪损失 $L = \mathbb{E}_{t,x_0,\epsilon}[||\epsilon - \epsilon_\theta(x_t, t)||^2]$

### 3. 噪声调度
- 线性调度：$\beta_t$ 线性增加
- 余弦调度：$\beta_t$ 遵循余弦函数
- 方差保持：确保噪声方差合理

### 4. 条件生成
- 分类器引导：使用分类器梯度引导生成
- 分类器无关引导：不需要单独训练分类器

### 5. 加速采样
- DDIM：确定性采样方法
- PLMS：伪线性多步采样
- DPM-Solver：快速求解器

## 代码结构

```
chapter-06-diffusion/
├── teaching.md              # 本章教学文档
├── exercise.md              # 练习指导
└── code/
    ├── models/              # 模型定义
    │   ├── diffusion.py     # 扩散模型基础
    │   ├── unet.py          # U-Net架构
    │   └── scheduler.py     # 噪声调度器
    ├── datasets/            # 数据集处理
    │   └── image_dataset.py # 图像数据集
    ├── trainers/            # 训练器
    │   └── diffusion_trainer.py
    ├── utils/               # 工具函数
    │   ├── metrics.py       # 评估指标
    │   ├── visualization.py # 可视化工具
    │   └── sampling.py      # 采样方法
    ├── configs/             # 配置文件
    │   └── experiment.yaml
    ├── experiment.py        # 主实验脚本
    └── test_exercise.py     # 测试代码
```

## 核心概念

### 1. 前向过程实现
```python
def forward_process(x0, t, betas):
    """前向扩散过程"""
    sqrt_alphas = torch.sqrt(1 - betas).cumprod(dim=0)
    sqrt_one_minus_alphas = torch.sqrt(1 - sqrt_alphas**2)

    noise = torch.randn_like(x0)
    xt = sqrt_alphas[t] * x0 + sqrt_one_minus_alphas[t] * noise
    return xt, noise
```

### 2. 反向过程实现
```python
def reverse_process(xt, t, model, betas):
    """反向生成过程"""
    predicted_noise = model(xt, t)
    # 计算均值
    alpha_t = 1 - betas[t]
    sqrt_alpha_t = torch.sqrt(alpha_t)
    mean = (xt - betas[t] / sqrt_one_minus_alphas[t] * predicted_noise) / sqrt_alpha_t

    if t > 0:
        noise = torch.randn_like(xt)
        variance = betas[t]
    else:
        noise, variance = 0, 0

    return mean + variance**0.5 * noise
```

### 3. U-Net架构
扩散模型通常使用U-Net作为去噪网络：
- 编码器-解码器结构
- 残差连接
- 注意力机制
- 时间步嵌入

### 4. 训练流程
1. 从数据集中采样$x_0$
2. 随机选择时间步$t$
3. 添加噪声得到$x_t$
4. 预测噪声$\epsilon_\theta(x_t, t)$
5. 计算MSE损失：$||\epsilon - \epsilon_\theta(x_t, t)||^2$

## 实验设计

### 实验1：扩散过程可视化
- 可视化不同时间步的噪声添加过程
- 观察数据分布如何逐渐变为高斯噪声

### 实验2：DDPM训练
- 在MNIST/Fashion-MNIST上训练DDPM
- 观察训练损失和生成质量变化

### 实验3：采样方法比较
- 比较不同采样方法（DDPM、DDIM、PLMS）
- 分析采样质量和速度权衡

### 实验4：条件生成
- 实现分类器引导的扩散模型
- 生成指定类别的图像

### 实验5：加速采样
- 实现DPM-Solver加速采样
- 比较不同步数的采样效果

## 评估指标

### 1. 生成质量评估
- FID（Frechet Inception Distance）
- IS（Inception Score）
- Precision & Recall

### 2. 采样效率
- NFE（Number of Function Evaluations）
- 采样时间
- 内存使用

### 3. 训练稳定性
- 损失曲线
- 梯度范数
- 参数更新

## 扩展阅读

### 1. 高级扩散模型
- **Stable Diffusion**：潜在扩散模型
- **Imagen**：文本到图像扩散模型
- **DALL-E 2**：CLIP引导的扩散模型

### 2. 理论扩展
- **Score-based Models**：分数匹配视角
- **Stochastic Differential Equations**：连续时间扩散
- **Flow Matching**：基于流的生成模型

### 3. 应用领域
- **图像生成与编辑**
- **音频合成**
- **分子生成**
- **视频生成**

## 实践建议

### 1. 调试技巧
- 从小规模数据集开始（如MNIST）
- 可视化中间过程
- 监控梯度统计

### 2. 性能优化
- 使用混合精度训练
- 实现checkpointing减少内存
- 优化采样过程

### 3. 实验记录
- 记录超参数选择
- 保存训练曲线
- 比较不同配置效果

## 总结
扩散模型已成为生成建模的重要方法，在图像、音频、文本等领域展现出强大能力。通过本章学习，你将掌握扩散模型的基本原理和实现方法，能够构建自己的扩散模型并进行实验。

---

*提示：在实际实验中，建议从简单的2D数据集开始，逐步扩展到图像数据。注意调整噪声调度和网络架构以适应不同数据集。*