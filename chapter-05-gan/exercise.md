# 第五章：流模型（Flow-based Models）练习

## 练习目标
通过实践加深对流模型的理解，掌握流模型的实现、训练和应用技巧，同时了解生成对抗网络（GAN）作为对比。

## 练习任务

### 任务1：流模型基本原理与2D分布建模

#### 1.1 基础任务
1. 实现简单的标准化流模型
   - 实现变量变换公式（Change of Variables）
   - 实现雅可比行列式计算
   - 使用2D玩具数据集（如高斯混合、环形分布）训练

2. 完成以下要求：
   - 实现可逆的仿射耦合层（Affine Coupling Layer）
   - 实现最大似然训练
   - 可视化原始分布、生成分布和隐空间

3. 观察和记录：
   - 对数似然随训练的变化
   - 生成样本的质量
   - 隐空间插值的平滑性

#### 1.2 进阶任务
1. 实现多种耦合层：
   - 加性耦合层（NICE）
   - 仿射耦合层（RealNVP）
   - 混合耦合层

2. 探索不同架构：
   - 堆叠多个耦合层
   - 使用不同的掩码模式（棋盘、通道）
   - 添加激活归一化（ActNorm）

### 任务2：RealNVP实现与图像生成

#### 2.1 基础任务
1. 实现RealNVP模型
   - 实现多尺度架构
   - 实现棋盘掩码和通道掩码
   - 使用MNIST数据集训练

2. 技术要求：
   - 至少4个耦合层
   - 适当的缩放层（squeeze和split）
   - 条件网络使用MLP

3. 完成以下可视化：
   - 生成图像对比（不同训练阶段）
   - 隐空间插值
   - 对数似然曲线

#### 2.2 进阶任务
1. 实现Glow模型改进：
   - 可逆1×1卷积
   - 激活归一化（ActNorm）
   - 仿射耦合层的改进

2. 扩展到彩色图像：
   - 使用CIFAR-10数据集
   - 处理RGB通道
   - 调整网络深度

### 任务3：流模型评估与对比

#### 3.1 基础任务
1. 实现流模型评估指标：
   - 负对数似然（NLL）
   - 比特位数（Bits per Dimension）
   - 生成样本质量评估

2. 对比不同流模型：
   - RealNVP vs. Glow
   - 不同耦合层数量的影响
   - 不同条件网络架构的影响

#### 3.2 进阶任务
1. 实现自回归流模型：
   - Masked Autoregressive Flow（MAF）
   - Inverse Autoregressive Flow（IAF）
   - 对比自回归流与耦合层流的优劣

2. 条件流模型：
   - 实现条件生成
   - 类别条件图像生成
   - 属性编辑

### 任务4：GAN简介与对比实验

#### 4.1 基础任务
1. 实现标准GAN模型（作为对比）
   - 实现生成器和判别器
   - 实现对抗训练
   - 使用相同数据集训练

2. 对比流模型与GAN：
   - 训练稳定性
   - 生成样本多样性
   - 似然计算能力
   - 隐空间操作能力

#### 4.2 进阶任务
1. 实现WGAN-GP（更稳定的GAN变种）
2. 对比不同生成模型在相同任务上的表现
3. 分析各自优缺点和适用场景

### 任务5：流模型应用实践

#### 5.1 密度估计
1. 使用流模型进行密度估计：
   - 训练高维数据分布模型
   - 异常检测应用
   - 数据增强

2. 可视化密度估计结果：
   - 概率密度等高线
   - 样本生成
   - 似然热力图

#### 5.2 数据压缩与解压缩
1. 实现基于流模型的数据压缩：
   - 利用流模型的可逆性
   - 计算压缩率
   - 重建质量评估

2. 应用到图像压缩：
   - 比较传统压缩算法
   - 分析计算复杂度
   - 评估视觉质量

## 实验指导

### 环境配置
1. 安装依赖：
   ```bash
   pip install torch torchvision matplotlib numpy scikit-image tensorboard
   ```

2. 数据准备：
   - MNIST、CIFAR-10数据集自动下载
   - 2D玩具数据集代码生成

### 代码结构
```
chapter-05-gan/code/
├── models/
│   ├── normalizing_flows.py  # 标准化流基类和耦合层
│   ├── flow_models.py        # RealNVP, Glow等完整模型
│   ├── gan.py                # 标准GAN（对比）
│   └── dcgan.py              # DCGAN（对比）
├── datasets/
│   ├── image_dataset.py      # 图像数据集加载
│   ├── toy_datasets.py       # 2D玩具数据集
│   └── noise_dataset.py      # 噪声生成器
├── trainers/
│   ├── flow_trainer.py       # 流模型训练器
│   └── gan_trainer.py        # GAN训练器
├── utils/
│   ├── flow_visualization.py # 流模型可视化工具
│   ├── gan_visualization.py  # GAN可视化工具
│   └── metrics.py            # 模型评估指标
├── configs/
│   └── experiment.yaml       # 实验配置
├── experiment.py             # 主实验脚本
└── test_exercise.py          # 测试代码
```

### 运行步骤
1. 配置实验参数（`configs/experiment.yaml`）
2. 运行流模型实验：
   ```bash
   cd chapter-05-gan/code
   python experiment.py --config configs/experiment.yaml --model flow
   ```
3. 运行GAN对比实验：
   ```bash
   python experiment.py --config configs/experiment.yaml --model gan
   ```
4. 运行测试：
   ```bash
   python test_exercise.py
   ```

### 调试建议
1. 从2D分布开始：先验证流模型在简单数据上的有效性
2. 监控对数似然：确保训练过程中NLL稳定下降
3. 检查可逆性：验证前向和反向变换的一致性
4. 梯度检查：使用`torch.autograd.gradcheck`验证雅可比计算
5. 数值稳定性：注意log-det计算中的数值问题

## 评估标准

### 基础要求（60%）
1. 能够运行所有基础任务
2. 理解流模型基本原理和变量变换公式
3. 掌握RealNVP模型的实现
4. 能够在2D分布上训练流模型

### 进阶要求（80%）
1. 完成Glow模型实现
2. 理解不同流模型变种的优劣
3. 能够评估和比较不同模型
4. 实现流模型在图像生成中的应用

### 优秀要求（100%）
1. 完成所有进阶任务
2. 实现自回归流模型
3. 进行流模型与GAN的深入对比
4. 创新改进（如新的耦合层设计、训练技巧）

## 提交要求
1. 完整的代码实现
2. 训练日志和生成样本
3. 实验报告（包含分析、可视化、结论）
4. 遇到的困难和解决方案

## 参考资料
- RealNVP论文：Density Estimation using Real NVP, ICLR 2017
- Glow论文：Generative Flow with Invertible 1×1 Convolutions, NeurIPS 2018
- Normalizing Flows综述：https://arxiv.org/abs/1912.02762
- PyTorch Flow Models：https://github.com/ikostrikov/pytorch-flows

## 注意事项
1. 流模型训练可能需要较多计算资源
2. 注意雅可比行列式计算中的数值稳定性
3. 保存检查点，便于继续训练和生成
4. 对比实验时保持超参数一致
5. 可视化是理解流模型的关键，多做可视化分析