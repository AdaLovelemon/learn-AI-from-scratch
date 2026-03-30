"""
扩散模型基础实现。
包含DDPM（Denoising Diffusion Probabilistic Models）核心组件。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Tuple, Union, List


class NoiseScheduler(nn.Module):
    """噪声调度器（管理扩散过程参数）"""

    def __init__(self, num_timesteps: int = 1000, schedule: str = 'linear',
                 beta_start: float = 1e-4, beta_end: float = 0.02):
        """
        参数:
            num_timesteps: 时间步数
            schedule: 调度类型 ('linear', 'cosine', 'squaredcos_cap_v2')
            beta_start: beta起始值
            beta_end: beta结束值
        """
        super().__init__()
        self.num_timesteps = num_timesteps
        self.schedule = schedule

        if schedule == 'linear':
            # 线性调度
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        elif schedule == 'cosine':
            # 余弦调度 (Improved DDPM)
            self.betas = self._cosine_beta_schedule(num_timesteps)
        elif schedule == 'squaredcos_cap_v2':
            # 改进的余弦调度 (Stable Diffusion)
            self.betas = self._squaredcos_cap_v2_schedule(num_timesteps)
        else:
            raise ValueError(f"未知调度类型: {schedule}")

        # 计算相关参数
        self.alphas = 1. - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1. - self.alpha_bars)

        # 反向过程参数
        self.sqrt_recip_alphas = torch.sqrt(1. / self.alphas)
        self.sqrt_recip_m1_alphas = torch.sqrt(1. / self.alphas - 1)

        # 后验方差参数
        self.posterior_variance = self.betas * (1. - self.alpha_bars[:-1]) / (1. - self.alpha_bars[1:])
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[0:1], self.posterior_variance[1:]]))

    def _cosine_beta_schedule(self, num_timesteps: int, s: float = 0.008) -> torch.Tensor:
        """余弦调度 (Improved DDPM)"""
        steps = num_timesteps + 1
        x = torch.linspace(0, num_timesteps, steps)
        alpha_bars = torch.cos(((x / num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alpha_bars = alpha_bars / alpha_bars[0]
        betas = 1 - (alpha_bars[1:] / alpha_bars[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def _squaredcos_cap_v2_schedule(self, num_timesteps: int) -> torch.Tensor:
        """改进的余弦调度 (Stable Diffusion)"""
        steps = num_timesteps + 1
        x = torch.linspace(0, num_timesteps, steps) / num_timesteps
        alpha_bars = (x / (1 + x**2)) ** 0.5
        alpha_bars = alpha_bars / alpha_bars[0]
        betas = 1 - (alpha_bars[1:] / alpha_bars[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def add_noise(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向扩散：添加噪声到数据

        参数:
            x0: 原始数据 [B, C, H, W]
            t: 时间步 [B]
            noise: 可选的自定义噪声

        返回:
            xt: 添加噪声后的数据
            noise: 使用的噪声
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_alpha_bar = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)

        xt = sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise
        return xt, noise

    def q_posterior_mean_variance(self, x0: torch.Tensor, xt: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算后验分布 q(x_{t-1}|x_t, x_0) 的均值和方差

        参数:
            x0: 原始数据
            xt: 时间步t的数据
            t: 时间步

        返回:
            posterior_mean: 后验均值
            posterior_variance: 后验方差
        """
        sqrt_alpha_bar_t = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)

        # 计算系数
        coeff1 = self.sqrt_recip_alphas[t].view(-1, 1, 1, 1)
        coeff2 = self.betas[t].view(-1, 1, 1, 1) / sqrt_one_minus_alpha_bar_t

        posterior_mean = coeff1 * (xt - coeff2 * x0)
        posterior_variance = self.posterior_variance[t].view(-1, 1, 1, 1)

        return posterior_mean, posterior_variance

    def get_alpha_bars(self, t: torch.Tensor) -> torch.Tensor:
        """获取alpha_bar值"""
        return self.alpha_bars[t].view(-1, 1, 1, 1)

    def get_sqrt_alpha_bars(self, t: torch.Tensor) -> torch.Tensor:
        """获取sqrt(alpha_bar)值"""
        return self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)

    def get_sqrt_one_minus_alpha_bars(self, t: torch.Tensor) -> torch.Tensor:
        """获取sqrt(1 - alpha_bar)值"""
        return self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)


class DenoisingDiffusion(nn.Module):
    """去噪扩散概率模型 (DDPM)"""

    def __init__(self, denoise_model: nn.Module, scheduler: NoiseScheduler,
                 pred_type: str = 'epsilon', loss_type: str = 'mse'):
        """
        参数:
            denoise_model: 去噪模型（通常是U-Net）
            scheduler: 噪声调度器
            pred_type: 预测类型 ('epsilon', 'x0', 'v')
            loss_type: 损失类型 ('mse', 'l1', 'huber')
        """
        super().__init__()
        self.denoise_model = denoise_model
        self.scheduler = scheduler
        self.pred_type = pred_type
        self.loss_type = loss_type

        self.num_timesteps = scheduler.num_timesteps

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播：预测噪声或原始数据

        参数:
            x: 带噪声的数据
            t: 时间步
            condition: 条件信息（可选）

        返回:
            prediction: 模型预测
        """
        if condition is not None:
            return self.denoise_model(x, t, condition)
        else:
            return self.denoise_model(x, t)

    def compute_loss(self, x0: torch.Tensor, condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算扩散损失

        参数:
            x0: 原始数据
            condition: 条件信息（可选）

        返回:
            loss: 损失值
        """
        batch_size = x0.shape[0]
        device = x0.device

        # 随机采样时间步
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=device).long()

        # 采样噪声
        noise = torch.randn_like(x0)

        # 添加噪声
        xt, noise = self.scheduler.add_noise(x0, t, noise)

        # 模型预测
        if condition is not None:
            pred = self.denoise_model(xt, t, condition)
        else:
            pred = self.denoise_model(xt, t)

        # 根据预测类型计算损失
        if self.pred_type == 'epsilon':
            # 预测噪声
            target = noise
        elif self.pred_type == 'x0':
            # 预测原始数据
            target = x0
        elif self.pred_type == 'v':
            # 预测v（速度）
            alpha_bar_t = self.scheduler.get_alpha_bars(t)
            sqrt_one_minus_alpha_bar_t = self.scheduler.get_sqrt_one_minus_alpha_bars(t)
            target = sqrt_one_minus_alpha_bar_t * noise - alpha_bar_t * x0
        else:
            raise ValueError(f"未知预测类型: {self.pred_type}")

        # 计算损失
        if self.loss_type == 'mse':
            loss = F.mse_loss(pred, target, reduction='mean')
        elif self.loss_type == 'l1':
            loss = F.l1_loss(pred, target, reduction='mean')
        elif self.loss_type == 'huber':
            loss = F.smooth_l1_loss(pred, target, reduction='mean')
        else:
            raise ValueError(f"未知损失类型: {self.loss_type}")

        return loss

    @torch.no_grad()
    def sample(self, num_samples: int, image_size: Tuple[int, int, int],
               condition: Optional[torch.Tensor] = None,
               guidance_scale: float = 0.0,
               ddim: bool = False, ddim_timesteps: int = 50,
               progress_callback=None) -> torch.Tensor:
        """
        生成样本

        参数:
            num_samples: 样本数量
            image_size: 图像尺寸 (C, H, W)
            condition: 条件信息
            guidance_scale: 引导比例（0表示无引导）
            ddim: 是否使用DDIM采样
            ddim_timesteps: DDIM采样步数
            progress_callback: 进度回调函数

        返回:
            samples: 生成的样本
        """
        device = next(self.parameters()).device
        channels, height, width = image_size

        # 初始化随机噪声
        x = torch.randn(num_samples, channels, height, width, device=device)

        if ddim:
            samples = self._ddim_sample(x, condition, guidance_scale, ddim_timesteps, progress_callback)
        else:
            samples = self._ddpm_sample(x, condition, guidance_scale, progress_callback)

        return samples

    @torch.no_grad()
    def _ddpm_sample(self, x: torch.Tensor, condition: Optional[torch.Tensor] = None,
                     guidance_scale: float = 0.0,
                     progress_callback=None) -> torch.Tensor:
        """标准DDPM采样"""
        device = x.device

        for i in reversed(range(self.num_timesteps)):
            t = torch.full((x.shape[0],), i, device=device, dtype=torch.long)

            # 预测噪声
            if guidance_scale > 0:
                # 分类器无关引导
                if condition is not None:
                    # 条件预测
                    pred_cond = self.denoise_model(x, t, condition)
                    # 无条件预测
                    pred_uncond = self.denoise_model(x, t, None)
                    # 引导组合
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
                else:
                    # 无条件的引导（使用零向量作为条件）
                    zero_cond = torch.zeros_like(condition) if condition is not None else None
                    pred_cond = self.denoise_model(x, t, zero_cond)
                    pred_uncond = self.denoise_model(x, t, None)
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            else:
                # 无引导
                pred = self.denoise_model(x, t, condition)

            # 计算均值
            alpha_t = self.scheduler.alphas[t].view(-1, 1, 1, 1)
            alpha_bar_t = self.scheduler.alpha_bars[t].view(-1, 1, 1, 1)
            beta_t = self.scheduler.betas[t].view(-1, 1, 1, 1)

            if self.pred_type == 'epsilon':
                # 预测噪声
                pred_epsilon = pred
                pred_x0 = (x - torch.sqrt(1 - alpha_bar_t) * pred_epsilon) / torch.sqrt(alpha_bar_t)
            elif self.pred_type == 'x0':
                # 预测原始数据
                pred_x0 = pred
                pred_epsilon = (x - torch.sqrt(alpha_bar_t) * pred_x0) / torch.sqrt(1 - alpha_bar_t)
            else:
                raise ValueError(f"采样不支持预测类型: {self.pred_type}")

            # 计算均值
            mean = (x - beta_t * pred_epsilon / torch.sqrt(1 - alpha_bar_t)) / torch.sqrt(alpha_t)

            if i > 0:
                # 添加噪声
                variance = self.scheduler.posterior_variance[t].view(-1, 1, 1, 1)
                noise = torch.randn_like(x)
                x = mean + torch.sqrt(variance) * noise
            else:
                x = mean

            if progress_callback is not None:
                progress_callback(self.num_timesteps - i, self.num_timesteps)

        return x

    @torch.no_grad()
    def _ddim_sample(self, x: torch.Tensor, condition: Optional[torch.Tensor] = None,
                     guidance_scale: float = 0.0,
                     ddim_timesteps: int = 50,
                     progress_callback=None) -> torch.Tensor:
        """DDIM采样（加速）"""
        device = x.device

        # 选择子序列时间步
        timesteps = torch.linspace(0, self.num_timesteps-1, ddim_timesteps, dtype=torch.long, device=device)

        for i in range(len(timesteps)-1, -1, -1):
            t_current = timesteps[i]
            t_prev = timesteps[i-1] if i > 0 else torch.tensor(-1, device=device)

            t = torch.full((x.shape[0],), t_current, device=device, dtype=torch.long)

            # 预测噪声
            if guidance_scale > 0:
                if condition is not None:
                    pred_cond = self.denoise_model(x, t, condition)
                    pred_uncond = self.denoise_model(x, t, None)
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
                else:
                    zero_cond = torch.zeros_like(condition) if condition is not None else None
                    pred_cond = self.denoise_model(x, t, zero_cond)
                    pred_uncond = self.denoise_model(x, t, None)
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            else:
                pred = self.denoise_model(x, t, condition)

            # 计算x0预测
            alpha_bar_t = self.scheduler.alpha_bars[t_current].view(-1, 1, 1, 1)
            sqrt_one_minus_alpha_bar_t = torch.sqrt(1 - alpha_bar_t)

            pred_x0 = (x - sqrt_one_minus_alpha_bar_t * pred) / torch.sqrt(alpha_bar_t)

            if t_prev >= 0:
                alpha_bar_t_prev = self.scheduler.alpha_bars[t_prev].view(-1, 1, 1, 1)
                sqrt_one_minus_alpha_bar_t_prev = torch.sqrt(1 - alpha_bar_t_prev)

                # DDIM更新规则
                direction = sqrt_one_minus_alpha_bar_t_prev * pred
                x = torch.sqrt(alpha_bar_t_prev) * pred_x0 + direction
            else:
                x = pred_x0

            if progress_callback is not None:
                progress_callback(len(timesteps) - i, len(timesteps))

        return x


class GaussianDiffusion(DenoisingDiffusion):
    """高斯扩散模型（兼容不同预测目标）"""

    def __init__(self, denoise_model: nn.Module, scheduler: NoiseScheduler,
                 pred_type: str = 'epsilon', loss_type: str = 'mse',
                 snr_weighted: bool = False):
        """
        参数:
            denoise_model: 去噪模型
            scheduler: 噪声调度器
            pred_type: 预测类型
            loss_type: 损失类型
            snr_weighted: 是否使用SNR加权损失
        """
        super().__init__(denoise_model, scheduler, pred_type, loss_type)
        self.snr_weighted = snr_weighted

    def compute_loss(self, x0: torch.Tensor, condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算损失，可选SNR加权
        """
        batch_size = x0.shape[0]
        device = x0.device

        # 随机采样时间步
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=device).long()

        # 采样噪声
        noise = torch.randn_like(x0)

        # 添加噪声
        xt, noise = self.scheduler.add_noise(x0, t, noise)

        # 模型预测
        if condition is not None:
            pred = self.denoise_model(xt, t, condition)
        else:
            pred = self.denoise_model(xt, t)

        # 根据预测类型计算目标
        if self.pred_type == 'epsilon':
            target = noise
        elif self.pred_type == 'x0':
            target = x0
        elif self.pred_type == 'v':
            alpha_bar_t = self.scheduler.get_alpha_bars(t)
            sqrt_one_minus_alpha_bar_t = self.scheduler.get_sqrt_one_minus_alpha_bars(t)
            target = sqrt_one_minus_alpha_bar_t * noise - alpha_bar_t * x0
        else:
            raise ValueError(f"未知预测类型: {self.pred_type}")

        # 计算基础损失
        if self.loss_type == 'mse':
            loss = F.mse_loss(pred, target, reduction='none')
        elif self.loss_type == 'l1':
            loss = F.l1_loss(pred, target, reduction='none')
        elif self.loss_type == 'huber':
            loss = F.smooth_l1_loss(pred, target, reduction='none', beta=0.1)
        else:
            raise ValueError(f"未知损失类型: {self.loss_type}")

        # 平均损失
        loss = loss.mean(dim=list(range(1, len(loss.shape))))

        # SNR加权（如果启用）
        if self.snr_weighted:
            alpha_bar_t = self.scheduler.alpha_bars[t]
            snr = alpha_bar_t / (1 - alpha_bar_t)
            weights = snr / (snr + 1)
            loss = loss * weights

        return loss.mean()


def create_diffusion_model(denoise_model: nn.Module, num_timesteps: int = 1000,
                           schedule: str = 'cosine', pred_type: str = 'epsilon',
                           loss_type: str = 'mse') -> DenoisingDiffusion:
    """
    创建扩散模型

    参数:
        denoise_model: 去噪模型
        num_timesteps: 时间步数
        schedule: 调度类型
        pred_type: 预测类型
        loss_type: 损失类型

    返回:
        diffusion_model: 扩散模型
    """
    scheduler = NoiseScheduler(num_timesteps=num_timesteps, schedule=schedule)
    model = DenoisingDiffusion(denoise_model, scheduler, pred_type, loss_type)
    return model


def create_gaussian_diffusion(denoise_model: nn.Module, num_timesteps: int = 1000,
                              schedule: str = 'cosine', pred_type: str = 'epsilon',
                              loss_type: str = 'mse', snr_weighted: bool = False) -> GaussianDiffusion:
    """
    创建高斯扩散模型

    参数:
        denoise_model: 去噪模型
        num_timesteps: 时间步数
        schedule: 调度类型
        pred_type: 预测类型
        loss_type: 损失类型
        snr_weighted: 是否使用SNR加权

    返回:
        diffusion_model: 高斯扩散模型
    """
    scheduler = NoiseScheduler(num_timesteps=num_timesteps, schedule=schedule)
    model = GaussianDiffusion(denoise_model, scheduler, pred_type, loss_type, snr_weighted)
    return model


def test_diffusion():
    """测试扩散模型"""
    print("=" * 60)
    print("测试扩散模型")
    print("=" * 60)

    try:
        # 测试噪声调度器
        print("1. 测试噪声调度器...")
        scheduler = NoiseScheduler(num_timesteps=10, schedule='linear')
        print(f"betas形状: {scheduler.betas.shape}")
        print(f"alpha_bars形状: {scheduler.alpha_bars.shape}")
        print(f"线性调度: {scheduler.betas}")

        # 测试余弦调度
        scheduler_cosine = NoiseScheduler(num_timesteps=10, schedule='cosine')
        print(f"余弦调度: {scheduler_cosine.betas}")

        # 测试前向扩散
        print("\n2. 测试前向扩散...")
        x0 = torch.randn(2, 3, 8, 8)
        t = torch.tensor([3, 5])
        xt, noise = scheduler.add_noise(x0, t)
        print(f"原始数据形状: {x0.shape}")
        print(f"加噪后形状: {xt.shape}")
        print(f"噪声形状: {noise.shape}")

        # 测试简单的去噪模型
        print("\n3. 测试简单的去噪模型...")
        class SimpleDenoiser(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 3, 3, padding=1)

            def forward(self, x, t, condition=None):
                return self.conv(x)

        denoiser = SimpleDenoiser()
        diffusion = create_diffusion_model(denoiser, num_timesteps=10)

        # 测试损失计算
        loss = diffusion.compute_loss(x0)
        print(f"损失值: {loss.item():.6f}")

        # 测试采样
        print("\n4. 测试采样...")
        with torch.no_grad():
            samples = diffusion.sample(2, (3, 8, 8), ddim=False)
            print(f"DDPM采样形状: {samples.shape}")

            samples_ddim = diffusion.sample(2, (3, 8, 8), ddim=True, ddim_timesteps=5)
            print(f"DDIM采样形状: {samples_ddim.shape}")

        print("\n✓ 扩散模型测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 扩散模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_diffusion()
    if success:
        print("\n扩散模型测试完成!")
    else:
        print("\n扩散模型测试失败!")