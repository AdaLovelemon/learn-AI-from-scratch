"""
扩散模型采样方法。
包含DDPM、DDIM、PLMS等采样算法。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Callable
import math


class Sampler:
    """采样器基类"""

    def __init__(self, model: nn.Module, scheduler, device: str = 'cuda'):
        """
        参数:
            model: 去噪模型
            scheduler: 噪声调度器
            device: 计算设备
        """
        self.model = model
        self.scheduler = scheduler
        self.device = device

        self.num_timesteps = scheduler.num_timesteps

    @torch.no_grad()
    def sample(self, num_samples: int, image_size: Tuple[int, int, int],
               condition: Optional[torch.Tensor] = None,
               guidance_scale: float = 0.0,
               progress_callback: Optional[Callable] = None) -> torch.Tensor:
        """
        生成样本（子类必须实现）

        参数:
            num_samples: 样本数量
            image_size: 图像尺寸 (C, H, W)
            condition: 条件信息
            guidance_scale: 引导比例
            progress_callback: 进度回调

        返回:
            samples: 生成的样本
        """
        raise NotImplementedError


class DDPMSampler(Sampler):
    """DDPM采样器（标准采样）"""

    def __init__(self, model: nn.Module, scheduler, device: str = 'cuda',
                 pred_type: str = 'epsilon'):
        """
        参数:
            model: 去噪模型
            scheduler: 噪声调度器
            device: 计算设备
            pred_type: 预测类型 ('epsilon', 'x0', 'v')
        """
        super().__init__(model, scheduler, device)
        self.pred_type = pred_type

    @torch.no_grad()
    def sample(self, num_samples: int, image_size: Tuple[int, int, int],
               condition: Optional[torch.Tensor] = None,
               guidance_scale: float = 0.0,
               progress_callback: Optional[Callable] = None) -> torch.Tensor:
        """
        DDPM采样
        """
        channels, height, width = image_size
        device = self.device

        # 初始化随机噪声
        x = torch.randn(num_samples, channels, height, width, device=device)

        for i in reversed(range(self.num_timesteps)):
            t = torch.full((num_samples,), i, device=device, dtype=torch.long)

            # 预测（带引导）
            if guidance_scale > 0:
                # 分类器无关引导
                if condition is not None:
                    pred_cond = self.model(x, t, condition)
                    pred_uncond = self.model(x, t, None)
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
                else:
                    zero_cond = torch.zeros_like(condition) if condition is not None else None
                    pred_cond = self.model(x, t, zero_cond)
                    pred_uncond = self.model(x, t, None)
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            else:
                pred = self.model(x, t, condition)

            # 根据预测类型计算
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
            elif self.pred_type == 'v':
                # 预测速度
                pred_v = pred
                pred_epsilon = torch.sqrt(alpha_bar_t) * pred_v + torch.sqrt(1 - alpha_bar_t) * x
                pred_x0 = torch.sqrt(alpha_bar_t) * x - torch.sqrt(1 - alpha_bar_t) * pred_v
            else:
                raise ValueError(f"未知预测类型: {self.pred_type}")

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


class DDIMSampler(Sampler):
    """DDIM采样器（加速采样）"""

    def __init__(self, model: nn.Module, scheduler, device: str = 'cuda',
                 pred_type: str = 'epsilon'):
        """
        参数:
            model: 去噪模型
            scheduler: 噪声调度器
            device: 计算设备
            pred_type: 预测类型
        """
        super().__init__(model, scheduler, device)
        self.pred_type = pred_type

    @torch.no_grad()
    def sample(self, num_samples: int, image_size: Tuple[int, int, int],
               condition: Optional[torch.Tensor] = None,
               guidance_scale: float = 0.0,
               ddim_timesteps: int = 50,
               eta: float = 0.0,
               progress_callback: Optional[Callable] = None) -> torch.Tensor:
        """
        DDIM采样

        参数:
            num_samples: 样本数量
            image_size: 图像尺寸
            condition: 条件信息
            guidance_scale: 引导比例
            ddim_timesteps: DDIM采样步数
            eta: 随机性参数 (0=确定性，1=随机)
            progress_callback: 进度回调

        返回:
            samples: 生成的样本
        """
        channels, height, width = image_size
        device = self.device

        # 选择子序列时间步
        timesteps = torch.linspace(0, self.num_timesteps-1, ddim_timesteps, dtype=torch.long, device=device)

        # 初始化随机噪声
        x = torch.randn(num_samples, channels, height, width, device=device)

        for i in range(len(timesteps)-1, -1, -1):
            t_current = timesteps[i]
            t_prev = timesteps[i-1] if i > 0 else torch.tensor(-1, device=device)

            t = torch.full((num_samples,), t_current, device=device, dtype=torch.long)

            # 预测（带引导）
            if guidance_scale > 0:
                if condition is not None:
                    pred_cond = self.model(x, t, condition)
                    pred_uncond = self.model(x, t, None)
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
                else:
                    zero_cond = torch.zeros_like(condition) if condition is not None else None
                    pred_cond = self.model(x, t, zero_cond)
                    pred_uncond = self.model(x, t, None)
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            else:
                pred = self.model(x, t, condition)

            # 计算x0预测
            alpha_bar_t = self.scheduler.alpha_bars[t_current].view(-1, 1, 1, 1)
            sqrt_one_minus_alpha_bar_t = torch.sqrt(1 - alpha_bar_t)

            if self.pred_type == 'epsilon':
                pred_epsilon = pred
                pred_x0 = (x - sqrt_one_minus_alpha_bar_t * pred_epsilon) / torch.sqrt(alpha_bar_t)
            elif self.pred_type == 'x0':
                pred_x0 = pred
                pred_epsilon = (x - torch.sqrt(alpha_bar_t) * pred_x0) / sqrt_one_minus_alpha_bar_t
            elif self.pred_type == 'v':
                pred_v = pred
                pred_epsilon = torch.sqrt(alpha_bar_t) * pred_v + sqrt_one_minus_alpha_bar_t * x
                pred_x0 = torch.sqrt(alpha_bar_t) * x - sqrt_one_minus_alpha_bar_t * pred_v
            else:
                raise ValueError(f"未知预测类型: {self.pred_type}")

            if t_prev >= 0:
                alpha_bar_t_prev = self.scheduler.alpha_bars[t_prev].view(-1, 1, 1, 1)
                sqrt_one_minus_alpha_bar_t_prev = torch.sqrt(1 - alpha_bar_t_prev)

                # DDIM更新规则
                sigma_t = eta * torch.sqrt((1 - alpha_bar_t_prev) / (1 - alpha_bar_t)) * torch.sqrt(1 - alpha_bar_t / alpha_bar_t_prev)

                direction = torch.sqrt(1 - alpha_bar_t_prev - sigma_t**2) * pred_epsilon
                random_noise = sigma_t * torch.randn_like(x) if eta > 0 else 0

                x = torch.sqrt(alpha_bar_t_prev) * pred_x0 + direction + random_noise
            else:
                x = pred_x0

            if progress_callback is not None:
                progress_callback(len(timesteps) - i, len(timesteps))

        return x


class PLMSSampler(Sampler):
    """Pseudo Linear Multi-step Sampler (PLMS)"""

    def __init__(self, model: nn.Module, scheduler, device: str = 'cuda',
                 pred_type: str = 'epsilon', order: int = 4):
        """
        参数:
            model: 去噪模型
            scheduler: 噪声调度器
            device: 计算设备
            pred_type: 预测类型
            order: PLMS阶数 (2, 3, 4)
        """
        super().__init__(model, scheduler, device)
        self.pred_type = pred_type
        self.order = order
        assert order in [2, 3, 4], "PLMS order must be 2, 3, or 4"

    @torch.no_grad()
    def sample(self, num_samples: int, image_size: Tuple[int, int, int],
               condition: Optional[torch.Tensor] = None,
               guidance_scale: float = 0.0,
               plms_timesteps: int = 50,
               progress_callback: Optional[Callable] = None) -> torch.Tensor:
        """
        PLMS采样
        """
        channels, height, width = image_size
        device = self.device

        # 选择子序列时间步
        timesteps = torch.linspace(0, self.num_timesteps-1, plms_timesteps, dtype=torch.long, device=device)

        # 初始化随机噪声
        x = torch.randn(num_samples, channels, height, width, device=device)

        # PLMS状态
        eps_list = []

        for i in range(len(timesteps)-1, -1, -1):
            t_current = timesteps[i]
            t_prev = timesteps[i-1] if i > 0 else torch.tensor(-1, device=device)

            t = torch.full((num_samples,), t_current, device=device, dtype=torch.long)

            # 预测（带引导）
            if guidance_scale > 0:
                if condition is not None:
                    pred_cond = self.model(x, t, condition)
                    pred_uncond = self.model(x, t, None)
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
                else:
                    zero_cond = torch.zeros_like(condition) if condition is not None else None
                    pred_cond = self.model(x, t, zero_cond)
                    pred_uncond = self.model(x, t, None)
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            else:
                pred = self.model(x, t, condition)

            # 根据预测类型计算epsilon
            alpha_bar_t = self.scheduler.alpha_bars[t_current].view(-1, 1, 1, 1)
            sqrt_one_minus_alpha_bar_t = torch.sqrt(1 - alpha_bar_t)

            if self.pred_type == 'epsilon':
                eps = pred
            elif self.pred_type == 'x0':
                pred_x0 = pred
                eps = (x - torch.sqrt(alpha_bar_t) * pred_x0) / sqrt_one_minus_alpha_bar_t
            elif self.pred_type == 'v':
                pred_v = pred
                eps = torch.sqrt(alpha_bar_t) * pred_v + sqrt_one_minus_alpha_bar_t * x
            else:
                raise ValueError(f"未知预测类型: {self.pred_type}")

            # 添加到epsilon列表
            eps_list.append(eps)

            if len(eps_list) > self.order:
                eps_list.pop(0)

            if t_prev >= 0:
                # PLMS更新规则
                alpha_bar_t_prev = self.scheduler.alpha_bars[t_prev].view(-1, 1, 1, 1)

                if len(eps_list) == 1:
                    # 一阶（等同于DDIM）
                    eps_prime = eps_list[0]
                elif len(eps_list) == 2:
                    # 二阶
                    eps_prime = (3 * eps_list[-1] - eps_list[-2]) / 2
                elif len(eps_list) == 3:
                    # 三阶
                    eps_prime = (23 * eps_list[-1] - 16 * eps_list[-2] + 5 * eps_list[-3]) / 12
                else:
                    # 四阶
                    eps_prime = (55 * eps_list[-1] - 59 * eps_list[-2] +
                                37 * eps_list[-3] - 9 * eps_list[-4]) / 24

                # 更新x
                pred_x0 = (x - sqrt_one_minus_alpha_bar_t * eps_prime) / torch.sqrt(alpha_bar_t)
                sqrt_one_minus_alpha_bar_t_prev = torch.sqrt(1 - alpha_bar_t_prev)

                direction = sqrt_one_minus_alpha_bar_t_prev * eps_prime
                x = torch.sqrt(alpha_bar_t_prev) * pred_x0 + direction

            else:
                x = (x - sqrt_one_minus_alpha_bar_t * eps) / torch.sqrt(alpha_bar_t)

            if progress_callback is not None:
                progress_callback(len(timesteps) - i, len(timesteps))

        return x


class DPMSolverSampler(Sampler):
    """DPM-Solver采样器（快速求解器）"""

    def __init__(self, model: nn.Module, scheduler, device: str = 'cuda',
                 pred_type: str = 'epsilon', order: int = 2):
        """
        参数:
            model: 去噪模型
            scheduler: 噪声调度器
            device: 计算设备
            pred_type: 预测类型
            order: DPM-Solver阶数 (1, 2, 3)
        """
        super().__init__(model, scheduler, device)
        self.pred_type = pred_type
        self.order = order
        assert order in [1, 2, 3], "DPM-Solver order must be 1, 2, or 3"

    @torch.no_grad()
    def sample(self, num_samples: int, image_size: Tuple[int, int, int],
               condition: Optional[torch.Tensor] = None,
               guidance_scale: float = 0.0,
               dpm_timesteps: int = 20,
               progress_callback: Optional[Callable] = None) -> torch.Tensor:
        """
        DPM-Solver采样
        """
        channels, height, width = image_size
        device = self.device

        # 选择时间步（对数间隔）
        timesteps = self._get_logsnr_timesteps(dpm_timesteps, device)

        # 初始化随机噪声
        x = torch.randn(num_samples, channels, height, width, device=device)

        # DPM-Solver状态
        if self.order >= 2:
            x_prev_list = [x]
        if self.order >= 3:
            logsnr_prev_list = [timesteps[0]]

        for i in range(len(timesteps)-1, -1, -1):
            t_current = timesteps[i]
            t_prev = timesteps[i-1] if i > 0 else torch.tensor(-1.0, device=device)

            t = self._logsnr_to_t(t_current).repeat(num_samples).long()

            # 预测（带引导）
            if guidance_scale > 0:
                if condition is not None:
                    pred_cond = self.model(x, t, condition)
                    pred_uncond = self.model(x, t, None)
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
                else:
                    zero_cond = torch.zeros_like(condition) if condition is not None else None
                    pred_cond = self.model(x, t, zero_cond)
                    pred_uncond = self.model(x, t, None)
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            else:
                pred = self.model(x, t, condition)

            # 转换为噪声预测
            logsnr = t_current
            alpha = torch.sqrt(torch.sigmoid(logsnr))
            sigma = torch.sqrt(torch.sigmoid(-logsnr))

            if self.pred_type == 'epsilon':
                eps = pred
                x0 = (x - sigma * eps) / alpha
            elif self.pred_type == 'x0':
                x0 = pred
                eps = (x - alpha * x0) / sigma
            else:
                raise ValueError(f"DPM-Solver目前只支持epsilon和x0预测类型")

            if t_prev >= 0:
                # DPM-Solver更新
                logsnr_prev = t_prev
                alpha_prev = torch.sqrt(torch.sigmoid(logsnr_prev))
                sigma_prev = torch.sqrt(torch.sigmoid(-logsnr_prev))

                if self.order == 1:
                    # 一阶（等同于DDIM）
                    x = alpha_prev * x0 + sigma_prev * eps
                else:
                    # 高阶DPM-Solver
                    raise NotImplementedError("高阶DPM-Solver暂未实现")

            else:
                x = x0

            # 更新状态
            if self.order >= 2 and t_prev >= 0:
                x_prev_list.append(x)
                if len(x_prev_list) > self.order:
                    x_prev_list.pop(0)

            if self.order >= 3 and t_prev >= 0:
                logsnr_prev_list.append(logsnr_prev)
                if len(logsnr_prev_list) > self.order:
                    logsnr_prev_list.pop(0)

            if progress_callback is not None:
                progress_callback(len(timesteps) - i, len(timesteps))

        return x

    def _get_logsnr_timesteps(self, num_timesteps: int, device: torch.device) -> torch.Tensor:
        """获取对数SNR时间步（对数间隔）"""
        min_logsnr = -20  # 对应t=1000
        max_logsnr = 20   # 对应t=0
        logsnrs = torch.linspace(max_logsnr, min_logsnr, num_timesteps, device=device)
        return logsnrs

    def _logsnr_to_t(self, logsnr: torch.Tensor) -> torch.Tensor:
        """将对数SNR转换为时间步索引"""
        # 简化实现：线性映射
        min_logsnr = -20
        max_logsnr = 20
        t = ((logsnr - max_logsnr) / (min_logsnr - max_logsnr) * self.num_timesteps).long()
        return torch.clamp(t, 0, self.num_timesteps-1)


def create_sampler(model: nn.Module, scheduler, sampler_type: str = 'ddpm',
                   device: str = 'cuda', **kwargs) -> Sampler:
    """
    创建采样器

    参数:
        model: 去噪模型
        scheduler: 噪声调度器
        sampler_type: 采样器类型 ('ddpm', 'ddim', 'plms', 'dpm')
        device: 计算设备
        **kwargs: 其他参数

    返回:
        sampler: 采样器实例
    """
    if sampler_type == 'ddpm':
        return DDPMSampler(model, scheduler, device, **kwargs)
    elif sampler_type == 'ddim':
        return DDIMSampler(model, scheduler, device, **kwargs)
    elif sampler_type == 'plms':
        return PLMSSampler(model, scheduler, device, **kwargs)
    elif sampler_type == 'dpm':
        return DPMSolverSampler(model, scheduler, device, **kwargs)
    else:
        raise ValueError(f"未知采样器类型: {sampler_type}")


def test_samplers():
    """测试采样器"""
    print("=" * 60)
    print("测试采样器")
    print("=" * 60)

    try:
        # 创建简单的模型和调度器
        from .diffusion import NoiseScheduler
        from .unet import SimpleUNet

        print("1. 创建测试模型和调度器...")
        scheduler = NoiseScheduler(num_timesteps=10, schedule='linear')
        model = SimpleUNet(in_channels=3, base_channels=32)

        # 测试DDPM采样器
        print("\n2. 测试DDPM采样器...")
        ddpm_sampler = create_sampler(model, scheduler, 'ddpm', 'cpu')
        samples = ddpm_sampler.sample(2, (3, 16, 16), guidance_scale=0.0)
        print(f"DDPM采样形状: {samples.shape}")

        # 测试DDIM采样器
        print("\n3. 测试DDIM采样器...")
        ddim_sampler = create_sampler(model, scheduler, 'ddim', 'cpu')
        samples_ddim = ddim_sampler.sample(2, (3, 16, 16), ddim_timesteps=5)
        print(f"DDIM采样形状: {samples_ddim.shape}")

        # 测试PLMS采样器
        print("\n4. 测试PLMS采样器...")
        plms_sampler = create_sampler(model, scheduler, 'plms', 'cpu')
        samples_plms = plms_sampler.sample(2, (3, 16, 16), plms_timesteps=5)
        print(f"PLMS采样形状: {samples_plms.shape}")

        # 测试条件采样
        print("\n5. 测试条件采样...")
        # 创建条件模型
        from .unet import ConditionalUNet
        cond_model = ConditionalUNet(in_channels=3, num_classes=10, base_channels=32)
        cond_sampler = create_sampler(cond_model, scheduler, 'ddim', 'cpu')

        labels = torch.randint(0, 10, (2,))
        samples_cond = cond_sampler.sample(2, (3, 16, 16), condition=labels, guidance_scale=7.5)
        print(f"条件采样形状: {samples_cond.shape}")

        print("\n✓ 采样器测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 采样器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_samplers()
    if success:
        print("\n采样器测试完成!")
    else:
        print("\n采样器测试失败!")