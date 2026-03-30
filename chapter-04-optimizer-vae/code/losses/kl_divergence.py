"""
KL散度损失函数。
实现前向KL和反向KL散度，支持高斯分布和蒙特卡洛估计。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def kl_gaussian_gaussian(mu1, logvar1, mu2, logvar2):
    """
    计算两个高斯分布之间的KL散度 D_KL(N1 || N2)

    参数:
        mu1: 分布1的均值 [batch_size, dim]
        logvar1: 分布1的对数方差 [batch_size, dim]
        mu2: 分布2的均值 [batch_size, dim]
        logvar2: 分布2的对数方差 [batch_size, dim]

    返回:
        kl: KL散度 [batch_size]
    """
    var1 = torch.exp(logvar1)
    var2 = torch.exp(logvar2)

    # KL(N1 || N2) = 0.5 * (tr(Σ2^{-1}Σ1) + (μ2-μ1)^T Σ2^{-1} (μ2-μ1) - k + log(det(Σ2)/det(Σ1)))
    # 对于对角协方差矩阵，简化计算
    kl = 0.5 * (torch.sum(var1 / var2, dim=1) +
                torch.sum((mu2 - mu1) ** 2 / var2, dim=1) -
                mu1.size(1) +
                torch.sum(logvar2 - logvar1, dim=1))

    return kl


def kl_standard_gaussian(mu, logvar):
    """
    计算高斯分布与标准高斯分布之间的KL散度 D_KL(N(μ,σ) || N(0, I))

    参数:
        mu: 均值 [batch_size, dim]
        logvar: 对数方差 [batch_size, dim]

    返回:
        kl: KL散度 [batch_size]
    """
    # KL = -0.5 * Σ(1 + log(σ^2) - μ^2 - σ^2)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - torch.exp(logvar), dim=1)
    return kl


def forward_kl_mc(data_dist, model_dist, n_samples=1000):
    """
    蒙特卡洛估计前向KL散度 D_KL(P || Q)

    参数:
        data_dist: 数据分布对象，需有log_prob方法
        model_dist: 模型分布对象，需有log_prob方法
        n_samples: 采样数量

    返回:
        kl_estimate: KL散度估计值
    """
    # 从数据分布采样
    samples = data_dist.sample((n_samples,))

    # 计算对数概率
    log_p = data_dist.log_prob(samples)
    log_q = model_dist.log_prob(samples)

    # 蒙特卡洛估计: E_{x~P}[log(P(x)/Q(x))]
    kl = torch.mean(log_p - log_q)
    return kl


def reverse_kl_mc(model_dist, data_dist, n_samples=1000):
    """
    蒙特卡洛估计反向KL散度 D_KL(Q || P)

    参数:
        model_dist: 模型分布对象，需有log_prob方法
        data_dist: 数据分布对象，需有log_prob方法
        n_samples: 采样数量

    返回:
        kl_estimate: KL散度估计值
    """
    # 从模型分布采样
    samples = model_dist.sample((n_samples,))

    # 计算对数概率
    log_q = model_dist.log_prob(samples)
    log_p = data_dist.log_prob(samples)

    # 蒙特卡洛估计: E_{x~Q}[log(Q(x)/P(x))]
    kl = torch.mean(log_q - log_p)
    return kl


class KLDivergenceLoss(nn.Module):
    """KL散度损失函数模块"""

    def __init__(self, mode='forward', reduction='mean'):
        """
        初始化KL散度损失

        参数:
            mode: 'forward' (D_KL(P||Q)) 或 'reverse' (D_KL(Q||P))
            reduction: 'mean', 'sum', 或 'none'
        """
        super().__init__()
        assert mode in ['forward', 'reverse'], "mode必须是'forward'或'reverse'"
        assert reduction in ['mean', 'sum', 'none'], "reduction必须是'mean', 'sum', 或'none'"

        self.mode = mode
        self.reduction = reduction

    def forward(self, p_params, q_params):
        """
        计算KL散度损失

        参数:
            p_params: 分布P的参数 (mu, logvar)
            q_params: 分布Q的参数 (mu, logvar)

        返回:
            kl_loss: KL散度损失
        """
        p_mu, p_logvar = p_params
        q_mu, q_logvar = q_params

        if self.mode == 'forward':
            # D_KL(P || Q)
            kl = kl_gaussian_gaussian(p_mu, p_logvar, q_mu, q_logvar)
        else:
            # D_KL(Q || P)
            kl = kl_gaussian_gaussian(q_mu, q_logvar, p_mu, p_logvar)

        # 应用reduction
        if self.reduction == 'mean':
            return kl.mean()
        elif self.reduction == 'sum':
            return kl.sum()
        else:
            return kl


class VAELoss(nn.Module):
    """VAE损失函数，支持不同的KL散度模式"""

    def __init__(self, recon_loss_type='mse', kl_mode='standard', kl_weight=1.0,
                 forward_kl_weight=1.0, reverse_kl_weight=1.0):
        """
        初始化VAE损失

        参数:
            recon_loss_type: 重建损失类型 ('mse', 'bce', 'forward_kl', 'reverse_kl')
            kl_mode: KL散度模式 ('standard', 'forward', 'reverse')
            kl_weight: KL散度项的权重
            forward_kl_weight: 前向KL权重（当recon_loss_type='forward_kl'时使用）
            reverse_kl_weight: 反向KL权重（当recon_loss_type='reverse_kl'时使用）
        """
        super().__init__()

        self.recon_loss_type = recon_loss_type
        self.kl_mode = kl_mode
        self.kl_weight = kl_weight
        self.forward_kl_weight = forward_kl_weight
        self.reverse_kl_weight = reverse_kl_weight

        # 重建损失
        if recon_loss_type == 'mse':
            self.recon_loss_fn = nn.MSELoss(reduction='sum')
        elif recon_loss_type == 'bce':
            self.recon_loss_fn = nn.BCELoss(reduction='sum')
        elif recon_loss_type in ['forward_kl', 'reverse_kl']:
            self.recon_loss_fn = None  # 使用KL散度作为重建损失
        else:
            raise ValueError(f"不支持的recon_loss_type: {recon_loss_type}")

    def forward(self, x, recon_mu, recon_logvar, mu, logvar, data_dist=None):
        """
        计算VAE损失

        参数:
            x: 输入数据 [batch_size, input_dim]
            recon_mu: 重建分布的均值 [batch_size, input_dim]
            recon_logvar: 重建分布的对数方差 [batch_size, input_dim]
            mu: 潜在空间均值 [batch_size, latent_dim]
            logvar: 潜在空间对数方差 [batch_size, latent_dim]
            data_dist: 数据分布对象（当使用KL散度作为重建损失时需要）

        返回:
            total_loss: 总损失
            recon_loss: 重建损失
            kl_loss: KL散度损失
        """
        batch_size = x.size(0)

        # 重建损失
        if self.recon_loss_type == 'mse':
            # MSE损失，假设重建输出是均值
            recon_loss = self.recon_loss_fn(recon_mu, x)
        elif self.recon_loss_type == 'bce':
            # BCE损失，假设重建输出经过sigmoid
            recon_sigmoid = torch.sigmoid(recon_mu)
            recon_loss = self.recon_loss_fn(recon_sigmoid, x)
        elif self.recon_loss_type == 'forward_kl':
            # 前向KL作为重建损失: D_KL(P_data || Q_model)
            if data_dist is None:
                raise ValueError("使用前向KL需要提供data_dist参数")
            # 这里简化处理：假设数据分布是高斯混合
            # 实际中需要更复杂的处理
            p_mu = x  # 简化：使用数据点作为均值
            p_logvar = torch.zeros_like(x)  # 简化：假设方差很小
            recon_loss = kl_gaussian_gaussian(p_mu, p_logvar, recon_mu, recon_logvar).sum()
            recon_loss = recon_loss * self.forward_kl_weight
        elif self.recon_loss_type == 'reverse_kl':
            # 反向KL作为重建损失: D_KL(Q_model || P_data)
            if data_dist is None:
                raise ValueError("使用反向KL需要提供data_dist参数")
            p_mu = x  # 简化
            p_logvar = torch.zeros_like(x)
            recon_loss = kl_gaussian_gaussian(recon_mu, recon_logvar, p_mu, p_logvar).sum()
            recon_loss = recon_loss * self.reverse_kl_weight
        else:
            recon_loss = torch.tensor(0.0).to(x.device)

        # KL散度损失（潜在空间）
        if self.kl_mode == 'standard':
            # 标准VAE KL: D_KL(q(z|x) || p(z))
            kl_loss = kl_standard_gaussian(mu, logvar).sum()
        elif self.kl_mode == 'forward':
            # 前向KL (通常不使用)
            p_mu = torch.zeros_like(mu)
            p_logvar = torch.zeros_like(logvar)
            kl_loss = kl_gaussian_gaussian(mu, logvar, p_mu, p_logvar).sum()
        elif self.kl_mode == 'reverse':
            # 反向KL
            p_mu = torch.zeros_like(mu)
            p_logvar = torch.zeros_like(logvar)
            kl_loss = kl_gaussian_gaussian(p_mu, p_logvar, mu, logvar).sum()
        else:
            kl_loss = torch.tensor(0.0).to(x.device)

        # 总损失
        total_loss = recon_loss + self.kl_weight * kl_loss

        return total_loss, recon_loss, kl_loss


def test_kl_divergence():
    """测试KL散度计算"""
    print("测试KL散度计算...")

    # 创建测试数据
    batch_size = 4
    dim = 2

    mu1 = torch.randn(batch_size, dim)
    logvar1 = torch.randn(batch_size, dim) * 0.5
    mu2 = torch.randn(batch_size, dim)
    logvar2 = torch.randn(batch_size, dim) * 0.5

    # 测试高斯-高斯KL
    kl_forward = kl_gaussian_gaussian(mu1, logvar1, mu2, logvar2)
    kl_reverse = kl_gaussian_gaussian(mu2, logvar2, mu1, logvar1)

    print(f"前向KL形状: {kl_forward.shape}")
    print(f"前向KL值: {kl_forward}")
    print(f"反向KL形状: {kl_reverse.shape}")
    print(f"反向KL值: {kl_reverse}")

    # 测试与标准高斯的KL
    kl_standard = kl_standard_gaussian(mu1, logvar1)
    print(f"标准KL形状: {kl_standard.shape}")
    print(f"标准KL值: {kl_standard}")

    # 测试KLDivergenceLoss模块
    print("\n测试KLDivergenceLoss模块...")
    forward_loss = KLDivergenceLoss(mode='forward', reduction='mean')
    reverse_loss = KLDivergenceLoss(mode='reverse', reduction='mean')

    loss_f = forward_loss((mu1, logvar1), (mu2, logvar2))
    loss_r = reverse_loss((mu1, logvar1), (mu2, logvar2))

    print(f"前向KL损失: {loss_f.item():.4f}")
    print(f"反向KL损失: {loss_r.item():.4f}")

    # 测试VAELoss模块
    print("\n测试VAELoss模块...")
    x = torch.randn(batch_size, dim)
    recon_mu = torch.randn(batch_size, dim)
    recon_logvar = torch.randn(batch_size, dim) * 0.5

    # MSE + 标准KL
    vae_loss_mse = VAELoss(recon_loss_type='mse', kl_mode='standard')
    total_loss_mse, recon_loss_mse, kl_loss_mse = vae_loss_mse(
        x, recon_mu, recon_logvar, mu1, logvar1)

    print(f"MSE+标准KL总损失: {total_loss_mse.item():.4f}")
    print(f"重建损失: {recon_loss_mse.item():.4f}")
    print(f"KL损失: {kl_loss_mse.item():.4f}")

    # 前向KL + 标准KL
    vae_loss_fkl = VAELoss(recon_loss_type='forward_kl', kl_mode='standard',
                          forward_kl_weight=1.0)
    total_loss_fkl, recon_loss_fkl, kl_loss_fkl = vae_loss_fkl(
        x, recon_mu, recon_logvar, mu1, logvar1, data_dist=None)

    print(f"\n前向KL+标准KL总损失: {total_loss_fkl.item():.4f}")
    print(f"重建损失: {recon_loss_fkl.item():.4f}")
    print(f"KL损失: {kl_loss_fkl.item():.4f}")

    return {
        'kl_forward': kl_forward,
        'kl_reverse': kl_reverse,
        'forward_loss': loss_f,
        'reverse_loss': loss_r,
        'vae_loss_mse': total_loss_mse,
        'vae_loss_fkl': total_loss_fkl
    }


if __name__ == "__main__":
    results = test_kl_divergence()
    print("\n测试完成!")