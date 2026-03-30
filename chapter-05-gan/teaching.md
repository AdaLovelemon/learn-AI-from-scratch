# 第五章：流模型（Flow-based Models）

## 教学目标
本章介绍流模型的基本原理、实现方法和应用场景，同时简要介绍生成对抗网络（GAN）作为对比。通过本章学习，你将能够：

1. 理解流模型的基本原理和数学基础（可逆变换、雅可比行列式）
2. 掌握Normalizing Flows、RealNVP、Glow等流模型的实现
3. 学习流模型的训练方法和评估指标
4. 应用流模型进行密度估计、数据生成和隐空间操作
5. 了解GAN的基本概念和与流模型的对比

## 教学内容

### 1. 流模型基本原理

#### 1.1 生成模型概述
- 生成模型分类：自回归模型、变分自编码器、生成对抗网络、流模型
- 流模型的优势：精确的似然计算、可逆变换、隐空间操作

#### 1.2 数学基础
- 变量变换公式（Change of Variables）
- 雅可比行列式（Jacobian Determinant）
- 对数似然计算
- 可逆神经网络（Invertible Neural Networks）

#### 1.3 流模型基本概念
- 双射变换（Bijective Transformation）
- 耦合层（Coupling Layer）
- 三角雅可比行列式
- 标准化流（Normalizing Flows）

### 2. 经典流模型

#### 2.1 NICE（Non-linear Independent Components Estimation）
- 加性耦合层
- 体积保持变换
- 尺度变换层

#### 2.2 RealNVP（Real-valued Non-Volume Preserving）
- 仿射耦合层
- 多尺度架构
- 棋盘掩码和通道掩码

#### 2.3 Glow
- 可逆1×1卷积
- 仿射耦合层改进
- 激活归一化（ActNorm）

#### 2.4 MAF（Masked Autoregressive Flow）和 IAF（Inverse Autoregressive Flow）
- 自回归流
- 并行化采样
- 变分推断中的应用

### 3. 流模型实现技术

#### 3.1 可逆层设计
- 耦合层实现
- 激活归一化
- 可逆卷积

#### 3.2 雅可比行列式计算
- 对数行列式近似
- 三角矩阵行列式
- 数值稳定性

#### 3.3 训练技巧
- 最大似然估计
- 数据预处理（logit变换）
- 温度参数调节

### 4. GAN简介（对比学习）

#### 4.1 GAN基本原理
- 生成器与判别器的对抗训练
- 极小极大博弈
- 常见变种：DCGAN, WGAN, CGAN

#### 4.2 流模型与GAN对比
- 似然计算 vs. 对抗训练
- 可逆性 vs. 单向生成
- 训练稳定性对比
- 应用场景差异

### 5. 流模型应用

#### 5.1 密度估计
- 数据分布建模
- 异常检测
- 数据增强

#### 5.2 数据生成
- 图像生成
- 语音合成
- 分子生成

#### 5.3 隐空间操作
- 特征解耦
- 属性编辑
- 插值生成

## 实验环境要求

- Python 3.8+
- PyTorch 1.10+
- CUDA 11.0+（推荐，支持GPU加速）
- Matplotlib（可视化）
- torchvision（数据集加载）

## 学习资源

### 推荐阅读
1. Dinh et al., "Density Estimation using Real NVP", ICLR 2017
2. Kingma & Dhariwal, "Glow: Generative Flow with Invertible 1×1 Convolutions", NeurIPS 2018
3. Papamakarios et al., "Normalizing Flows for Probabilistic Modeling and Inference", JMLR 2021
4. Goodfellow et al., "Generative Adversarial Networks", NeurIPS 2014（GAN对比）

### 在线资源
- PyTorch Flow Models示例
- TensorFlow Probability Normalizing Flows
- Flow-based Deep Generative Models综述

## 教学代码说明

教学代码位于`code/`目录下，包含以下模块：

1. `models/` - 流模型和GAN模型实现
   - `flow_models.py` - 流模型实现（RealNVP, Glow等）
   - `normalizing_flows.py` - 标准化流基类和耦合层
   - `gan.py` - 标准GAN模型（对比学习）
   - `dcgan.py` - DCGAN模型（对比学习）

2. `datasets/` - 数据集处理
   - `image_dataset.py` - 图像数据集加载
   - `noise_dataset.py` - 噪声生成器
   - `toy_datasets.py` - 玩具数据集（2D分布）

3. `trainers/` - 训练器
   - `flow_trainer.py` - 流模型训练器
   - `gan_trainer.py` - GAN训练器（对比）

4. `utils/` - 工具函数
   - `flow_visualization.py` - 流模型可视化工具
   - `gan_visualization.py` - GAN可视化工具
   - `metrics.py` - 模型评估指标

5. `configs/` - 配置文件
   - `experiment.yaml` - 实验配置

6. `experiment.py` - 主实验脚本

## 实践建议

1. 从简单2D分布开始，理解流模型的基本原理
2. 先实现RealNVP，再尝试Glow等更复杂的模型
3. 调整耦合层数量、隐藏层维度等超参数
4. 可视化数据分布、生成样本和隐空间插值
5. 比较流模型和GAN在相同任务上的表现

## 评估标准

1. 理解流模型原理和变量变换公式
2. 能够实现RealNVP、Glow等流模型
3. 能够计算和优化对数似然
4. 能够使用流模型进行密度估计和数据生成
5. 了解流模型与GAN等生成模型的对比