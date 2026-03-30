# 第六章练习：扩散模型

## 练习目标
通过实现扩散模型的核心组件，掌握扩散模型的训练和采样过程。完成以下任务，你将能够：
1. 实现扩散过程的前向和反向过程
2. 构建U-Net去噪网络
3. 训练DDPM模型生成图像
4. 实现加速采样方法
5. 探索条件生成技术

## 任务概览

### 任务1：扩散过程基础实现
**目标**：实现扩散模型的前向和反向过程

**要求**：
1. 实现噪声调度器（线性调度和余弦调度）
2. 实现前向扩散过程：给定原始数据$x_0$和时间步$t$，计算$x_t$
3. 实现反向生成过程：给定$x_t$和时间步$t$，预测$x_{t-1}$
4. 验证前向-反向过程的一致性

**检查点**：
- [ ] 噪声调度器实现
- [ ] 前向过程函数
- [ ] 反向过程函数
- [ ] 一致性测试通过

### 任务2：U-Net去噪网络
**目标**：实现用于扩散模型的U-Net架构

**要求**：
1. 实现U-Net的基本块（下采样块、上采样块、残差块）
2. 集成时间步嵌入（正弦位置编码）
3. 添加注意力机制（自注意力或交叉注意力）
4. 实现条件U-Net（支持类别条件）

**检查点**：
- [ ] U-Net基础架构
- [ ] 时间步嵌入
- [ ] 注意力机制
- [ ] 条件U-Net实现

### 任务3：DDPM训练
**目标**：训练完整的DDPM模型

**要求**：
1. 实现扩散模型训练器
2. 设计训练循环：采样时间步、添加噪声、预测噪声、计算损失
3. 实现模型保存和加载
4. 监控训练过程（损失曲线、生成样本）

**数据集**：
- 初级：MNIST或Fashion-MNIST
- 中级：CIFAR-10
- 高级：自定义数据集

**检查点**：
- [ ] 训练器实现
- [ ] 训练循环
- [ ] 模型保存/加载
- [ ] 训练监控

### 任务4：采样与生成
**目标**：实现扩散模型的采样过程

**要求**：
1. 实现标准DDPM采样（T步采样）
2. 实现DDIM采样（加速采样）
3. 实现PLMS采样
4. 比较不同采样方法的质量和速度

**检查点**：
- [ ] DDPM采样
- [ ] DDIM采样
- [ ] PLMS采样
- [ ] 采样方法比较

### 任务5：条件生成与评估
**目标**：实现条件扩散模型并进行评估

**要求**：
1. 实现分类器引导的扩散模型
2. 实现分类器无关引导（CFG）
3. 计算生成质量指标（FID、IS）
4. 可视化不同条件下的生成结果

**检查点**：
- [ ] 分类器引导实现
- [ ] CFG实现
- [ ] 评估指标计算
- [ ] 条件生成可视化

## 详细指导

### 任务1：扩散过程基础实现

#### 步骤1：噪声调度器
创建`Scheduler`类，支持多种噪声调度策略：

```python
class NoiseScheduler:
    def __init__(self, num_timesteps=1000, schedule='linear'):
        self.num_timesteps = num_timesteps
        self.schedule = schedule

        if schedule == 'linear':
            self.betas = torch.linspace(1e-4, 0.02, num_timesteps)
        elif schedule == 'cosine':
            # 实现余弦调度
            pass
        elif schedule == 'squaredcos_cap_v2':
            # 改进的余弦调度
            pass

        self.alphas = 1. - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
```

#### 步骤2：前向过程
```python
def forward_diffusion(x0, t, scheduler):
    """添加噪声到数据"""
    sqrt_alpha_bar = torch.sqrt(scheduler.alpha_bars[t])
    sqrt_one_minus_alpha_bar = torch.sqrt(1 - scheduler.alpha_bars[t])

    noise = torch.randn_like(x0)
    xt = sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise

    return xt, noise
```

#### 步骤3：反向过程
```python
def reverse_diffusion(xt, t, model, scheduler):
    """从噪声中恢复数据"""
    # 预测噪声
    predicted_noise = model(xt, t)

    # 计算均值
    alpha_t = scheduler.alphas[t]
    alpha_bar_t = scheduler.alpha_bars[t]

    if t > 0:
        beta_t = scheduler.betas[t]
        sigma_t = torch.sqrt(beta_t)
        noise = torch.randn_like(xt)
    else:
        sigma_t = 0
        noise = 0

    # 计算x_{t-1}
    x_prev = (1 / torch.sqrt(alpha_t)) * (xt - (1 - alpha_t) / torch.sqrt(1 - alpha_bar_t) * predicted_noise)
    x_prev = x_prev + sigma_t * noise

    return x_prev
```

### 任务2：U-Net实现要点

#### 时间步嵌入
```python
class TimestepEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        # 正弦位置编码
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

        return emb
```

#### 注意力块
```python
class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)

        qkv = self.qkv(h).reshape(B, 3, C, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        attn = torch.einsum('bci,bcj->bij', q, k) * (C ** -0.5)
        attn = F.softmax(attn, dim=-1)

        h = torch.einsum('bij,bcj->bci', attn, v)
        h = h.reshape(B, C, H, W)

        return x + self.proj_out(h)
```

### 任务3：训练策略

#### 训练循环
```python
def train_step(model, batch, scheduler, optimizer, device):
    model.train()

    # 准备数据
    x0 = batch.to(device)
    B = x0.shape[0]

    # 采样时间步
    t = torch.randint(0, scheduler.num_timesteps, (B,), device=device).long()

    # 前向扩散
    xt, noise = forward_diffusion(x0, t, scheduler)

    # 预测噪声
    predicted_noise = model(xt, t)

    # 计算损失
    loss = F.mse_loss(predicted_noise, noise)

    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()
```

#### 监控训练
- 记录训练损失
- 定期生成样本
- 保存模型检查点
- 可视化训练过程

### 任务4：采样实现

#### DDIM采样
```python
def ddim_sample(model, scheduler, num_samples, image_size, device, ddim_timesteps=50):
    """DDIM采样"""
    # 选择子序列时间步
    timesteps = torch.linspace(0, scheduler.num_timesteps-1, ddim_timesteps, dtype=torch.long)

    # 从噪声开始
    x = torch.randn(num_samples, 3, image_size, image_size, device=device)

    for i in range(len(timesteps)-1, -1, -1):
        t = timesteps[i]

        # 预测噪声
        predicted_noise = model(x, t)

        # DDIM更新规则
        alpha_bar_t = scheduler.alpha_bars[t]
        alpha_bar_t_prev = scheduler.alpha_bars[timesteps[i-1]] if i > 0 else 1

        pred_x0 = (x - torch.sqrt(1 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t)
        direction = torch.sqrt(1 - alpha_bar_t_prev) * predicted_noise

        x = torch.sqrt(alpha_bar_t_prev) * pred_x0 + direction

    return x
```

### 任务5：条件生成

#### 分类器无关引导（CFG）
```python
def cfg_sample(model, scheduler, class_labels, guidance_scale=7.5):
    """分类器无关引导采样"""
    # 无条件预测
    unconditional_pred = model(x, t, class_labels=None)

    # 条件预测
    conditional_pred = model(x, t, class_labels=class_labels)

    # 引导组合
    predicted_noise = unconditional_pred + guidance_scale * (conditional_pred - unconditional_pred)

    return predicted_noise
```

## 评估标准

### 代码质量
- 模块化设计
- 代码注释
- 错误处理
- 可读性

### 功能完整性
- 所有要求的功能实现
- 正确的数学公式
- 合理的超参数选择

### 实验效果
- 训练损失收敛
- 生成样本质量
- 采样速度合理
- 条件生成准确

## 扩展挑战

### 挑战1：潜在扩散模型
实现Stable Diffusion的简化版本，在潜在空间进行扩散。

### 挑战2：文本到图像生成
结合CLIP模型，实现文本引导的图像生成。

### 挑战3：视频扩散模型
扩展扩散模型到视频生成，考虑时间维度一致性。

### 挑战4：3D扩散模型
实现点云或体素的3D扩散模型。

## 调试建议

### 常见问题
1. **训练不稳定**：降低学习率，检查梯度
2. **生成质量差**：增加时间步，调整噪声调度
3. **内存不足**：减小批次大小，使用梯度累积
4. **采样速度慢**：使用DDIM或DPM-Solver加速

### 验证方法
1. **前向-反向一致性**：验证扩散过程可逆
2. **损失曲线**：确保训练损失下降
3. **生成样本**：检查生成样本的多样性和质量
4. **指标评估**：计算FID/IS等客观指标

## 提交要求

完成所有任务后，提交以下内容：
1. 完整的代码实现
2. 训练日志和损失曲线
3. 生成样本示例
4. 评估指标结果
5. 实验报告（问题分析、解决方案、结果讨论）

## 参考资料
- Ho et al. "Denoising Diffusion Probabilistic Models" (2020)
- Song et al. "Denoising Diffusion Implicit Models" (2020)
- Dhariwal & Nichol. "Diffusion Models Beat GANs on Image Synthesis" (2021)
- Rombach et al. "High-Resolution Image Synthesis with Latent Diffusion Models" (2022)

---

*提示：建议按照任务顺序逐步实现，每个任务完成后进行充分测试。扩散模型训练可能需要较长时间，建议使用GPU加速。*