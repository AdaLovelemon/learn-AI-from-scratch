# 第四章：自定义 Optimizer 与变分自编码器 (VAE)

## 本章目标
深入优化算法与生成式模型的概率解释。

## 优化器原理
### PyTorch 优化器基础
PyTorch 的优化器负责更新模型参数以最小化损失函数。所有优化器都继承自 `torch.optim.Optimizer` 基类。

#### 优化器基本结构
```python
class CustomOptimizer(torch.optim.Optimizer):
    def __init__(self, params, lr=0.01):
        defaults = dict(lr=lr)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            for p in group['params']:
                if p.grad is None:
                    continue

                # 参数更新逻辑
                p.data.add_(p.grad, alpha=-lr)

        return loss
```

### 自适应优化算法：AdaNAG
AdaNAG 结合了自适应学习率（如 Adam）和 Nesterov 动量（如 NAG）的优点。

#### 算法原理
1. **动量累积**：积累梯度的指数移动平均
2. **自适应学习率**：根据梯度平方调整每个参数的学习率
3. **Nesterov 动量**：使用"前瞻"梯度更新

#### AdaNAG 更新规则
```
m_t = β1 * m_{t-1} + (1 - β1) * g_t
v_t = β2 * v_{t-1} + (1 - β2) * g_t^2

m̂_t = m_t / (1 - β1^t)
v̂_t = v_t / (1 - β2^t)

θ_t = θ_{t-1} - η * (β1 * m̂_t + (1 - β1) * g_t) / (√v̂_t + ε)
```

### AdaNAG 实现
```python
import torch
import math

class AdaNAG(torch.optim.Optimizer):
    """AdaNAG: Adaptive Nesterov Momentum Optimizer"""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.data
                if group['weight_decay'] != 0:
                    grad = grad.add(p.data, alpha=group['weight_decay'])

                state = self.state[p]

                # 初始化状态
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']
                state['step'] += 1

                # 更新一阶矩和二阶矩
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # 偏差校正
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                step_size = group['lr'] * math.sqrt(bias_correction2) / bias_correction1

                # Nesterov 动量更新
                p.data.addcdiv_(
                    exp_avg.mul(beta1).add(grad, alpha=1 - beta1),
                    exp_avg_sq.sqrt().add(group['eps']),
                    value=-step_size
                )

        return loss
```

## 学习率调度器 (Scheduler)
学习率调度器动态调整学习率，有助于模型收敛和提高性能。

### 常用调度器
1. **StepLR**：每隔固定步数衰减学习率
2. **MultiStepLR**：在指定epoch衰减
3. **ExponentialLR**：指数衰减
4. **CosineAnnealingLR**：余弦退火
5. **ReduceLROnPlateau**：当指标停止改善时衰减

### 自定义调度器示例
```python
from torch.optim.lr_scheduler import _LRScheduler

class WarmupCosineAnnealingLR(_LRScheduler):
    """热身 + 余弦退火调度器"""

    def __init__(self, optimizer, warmup_epochs, total_epochs, eta_min=0):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.eta_min = eta_min
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # 线性热身
            return [
                base_lr * (self.last_epoch + 1) / self.warmup_epochs
                for base_lr in self.base_lrs
            ]
        else:
            # 余弦退火
            progress = (self.last_epoch - self.warmup_epochs) / \
                      (self.total_epochs - self.warmup_epochs)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return [
                self.eta_min + (base_lr - self.eta_min) * cosine_decay
                for base_lr in self.base_lrs
            ]
```

## 自编码器 (Autoencoder)
自编码器是一种无监督学习模型，用于学习数据的有效表示。

### 自编码器结构
- **编码器**：将输入压缩为潜在表示
- **解码器**：从潜在表示重建输入

```python
class Autoencoder(nn.Module):
    """简单的自编码器"""

    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()

        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU()
        )

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()  # 输出在[0, 1]范围
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)
```

## 变分自编码器 (VAE)
VAE 是一种生成模型，通过引入概率编码器学习数据的潜在分布。

### VAE 原理
1. **概率编码器**：学习输入的后验分布 q(z|x)
2. **重参数化技巧**：使梯度可以通过随机采样传播
3. **KL 散度正则化**：鼓励潜在空间接近先验分布（通常为标准正态分布）

### 损失函数
```
VAE损失 = 重建损失 + KL散度
重建损失 = -E[log p(x|z)]  # 通常使用MSE或BCE
KL散度 = D_KL(q(z|x) || p(z))  # p(z) = N(0, I)
```

### 重参数化技巧 (Reparameterization Trick)
```python
def reparameterize(mu, logvar):
    """
    重参数化采样

    参数:
        mu: 均值
        logvar: 对数方差

    返回:
        z: 采样得到的潜在变量
    """
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std
```

### VAE 实现
```python
class VAE(nn.Module):
    """变分自编码器"""

    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()

        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # 潜在空间的均值和方差
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar

    def loss_function(self, x_recon, x, mu, logvar):
        """VAE损失函数"""
        # 重建损失（二进制交叉熵）
        recon_loss = F.binary_cross_entropy(x_recon, x, reduction='sum')

        # KL散度
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        return recon_loss + kl_loss
```

## 生成 MNIST 数字
使用 VAE 生成特定数字（如数字 '0'）的示例：

```python
def train_vae_on_digit(digit=0):
    """训练VAE生成特定数字"""
    # 加载MNIST，只选择指定数字
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.view(-1))  # 展平
    ])

    dataset = datasets.MNIST('./data', train=True, download=True,
                           transform=transform)
    # 筛选数字
    idx = dataset.targets == digit
    dataset.data = dataset.data[idx]
    dataset.targets = dataset.targets[idx]

    # 创建数据加载器
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    # 创建VAE模型
    model = VAE(input_dim=784, hidden_dim=400, latent_dim=20)

    # 训练...
    # ...
```

## 总结
本章介绍了自定义优化器（AdaNAG）的实现、学习率调度器的使用、自编码器和变分自编码器的原理与实现。VAE 作为重要的生成模型，通过重参数化技巧和 KL 散度正则化，能够学习数据的潜在分布并生成新样本。