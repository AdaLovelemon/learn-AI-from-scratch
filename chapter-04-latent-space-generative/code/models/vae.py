"""
变分自编码器（VAE）模型。
用于学习混合高斯分布的生成模型。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class VAE(nn.Module):
    """变分自编码器"""

    def __init__(self, input_dim=2, hidden_dim=128, latent_dim=10):
        """
        初始化VAE模型。

        参数:
            input_dim: 输入维度（默认：2，对应二维数据）
            hidden_dim: 隐藏层维度（默认：128）
            latent_dim: 潜在空间维度（默认：10）
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        # 潜在空间的均值和方差
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim * 2)  # 输出均值和方差
        )

    def encode(self, x):
        """
        编码输入数据到潜在空间

        参数:
            x: 输入数据 [batch_size, input_dim]

        返回:
            mu: 均值 [batch_size, latent_dim]
            logvar: 对数方差 [batch_size, latent_dim]
        """
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def decode(self, z):
        """
        从潜在变量解码

        参数:
            z: 潜在变量 [batch_size, latent_dim]

        返回:
            mu: 输出分布的均值 [batch_size, input_dim]
            logvar: 输出分布的对数方差 [batch_size, input_dim]
        """
        output = self.decoder(z)
        mu, logvar = output.chunk(2, dim=-1)
        return mu, logvar

    def forward(self, x):
        """
        前向传播

        参数:
            x: 输入数据 [batch_size, input_dim]

        返回:
            x_recon: 重建数据 [batch_size, input_dim]
            mu: 潜在空间均值 [batch_size, latent_dim]
            logvar: 潜在空间对数方差 [batch_size, latent_dim]
            recon_mu: 重建分布的均值 [batch_size, input_dim]
            recon_logvar: 重建分布的对数方差 [batch_size, input_dim]
        """
        # 编码
        mu, logvar = self.encode(x)

        # 重参数化采样
        z = reparameterize(mu, logvar)

        # 解码
        recon_mu, recon_logvar = self.decode(z)

        return recon_mu, recon_logvar, mu, logvar

    def sample(self, n_samples, device='cpu'):
        """
        从先验分布采样并生成样本

        参数:
            n_samples: 采样数量
            device: 设备

        返回:
            samples: 生成的样本 [n_samples, input_dim]
        """
        # 从标准正态分布采样潜在变量
        z = torch.randn(n_samples, self.latent_dim).to(device)

        # 解码
        mu, logvar = self.decode(z)

        # 从输出分布采样
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        samples = mu + eps * std

        return samples

    def reconstruct(self, x):
        """
        重建输入数据

        参数:
            x: 输入数据 [batch_size, input_dim]

        返回:
            recon: 重建数据 [batch_size, input_dim]
        """
        recon_mu, recon_logvar, mu, logvar = self.forward(x)
        return recon_mu  # 返回均值作为重建结果


class ConditionalVAE(nn.Module):
    """条件变分自编码器（可选挑战任务）"""

    def __init__(self, input_dim=2, hidden_dim=128, latent_dim=10, num_classes=5):
        """
        初始化条件VAE。

        参数:
            input_dim: 输入维度
            hidden_dim: 隐藏层维度
            latent_dim: 潜在空间维度
            num_classes: 类别数量（默认：5，对应5个高斯分量）
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        # 类别嵌入
        self.label_embedding = nn.Embedding(num_classes, hidden_dim // 4)

        # 编码器（输入 + 类别）
        encoder_input_dim = input_dim + hidden_dim // 4
        self.encoder = nn.Sequential(
            nn.Linear(encoder_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)

        # 解码器（潜在变量 + 类别）
        decoder_input_dim = latent_dim + hidden_dim // 4
        self.decoder = nn.Sequential(
            nn.Linear(decoder_input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim * 2)
        )

    def encode(self, x, labels):
        """编码"""
        label_emb = self.label_embedding(labels)
        encoder_input = torch.cat([x, label_emb], dim=-1)
        h = self.encoder(encoder_input)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def decode(self, z, labels):
        """解码"""
        label_emb = self.label_embedding(labels)
        decoder_input = torch.cat([z, label_emb], dim=-1)
        output = self.decoder(decoder_input)
        mu, logvar = output.chunk(2, dim=-1)
        return mu, logvar

    def forward(self, x, labels):
        """前向传播"""
        mu, logvar = self.encode(x, labels)
        z = reparameterize(mu, logvar)
        recon_mu, recon_logvar = self.decode(z, labels)
        return recon_mu, recon_logvar, mu, logvar


def test_vae():
    """测试VAE模型"""
    print("测试VAE模型...")

    # 创建模型
    input_dim = 2
    hidden_dim = 64
    latent_dim = 5

    vae = VAE(input_dim, hidden_dim, latent_dim)
    print(f"模型架构:\n{vae}")
    print(f"参数量: {sum(p.numel() for p in vae.parameters()):,}")

    # 测试前向传播
    batch_size = 16
    x = torch.randn(batch_size, input_dim)
    recon_mu, recon_logvar, mu, logvar = vae(x)

    print(f"\n输入形状: {x.shape}")
    print(f"重建均值形状: {recon_mu.shape}")
    print(f"重建对数方差形状: {recon_logvar.shape}")
    print(f"潜在空间均值形状: {mu.shape}")
    print(f"潜在空间对数方差形状: {logvar.shape}")

    # 测试采样
    n_samples = 5
    samples = vae.sample(n_samples)
    print(f"\n采样形状: {samples.shape}")

    # 测试重建
    recon = vae.reconstruct(x)
    print(f"重建形状: {recon.shape}")

    # 测试条件VAE（可选）
    print("\n测试条件VAE...")
    cvae = ConditionalVAE(input_dim, hidden_dim, latent_dim, num_classes=5)
    labels = torch.randint(0, 5, (batch_size,))
    recon_mu_c, recon_logvar_c, mu_c, logvar_c = cvae(x, labels)
    print(f"条件VAE重建形状: {recon_mu_c.shape}")

    return vae, cvae


if __name__ == "__main__":
    vae, cvae = test_vae()
    print("\n测试完成!")