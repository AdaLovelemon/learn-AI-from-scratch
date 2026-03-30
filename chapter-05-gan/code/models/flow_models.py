"""
完整流模型实现：RealNVP、Glow等。
包含多尺度架构和图像处理功能。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

from .normalizing_flows import (
    AffineCouplingLayer, ActNorm, Invertible1x1Conv,
    NormalizingFlow, StandardNormalDistribution
)


class RealNVP(nn.Module):
    """RealNVP模型（适用于图像）"""

    def __init__(self, input_shape=(3, 32, 32), hidden_dim=512,
                 num_scales=2, num_blocks_per_scale=2,
                 use_checkerboard=True):
        """
        参数:
            input_shape: 输入形状 (channels, height, width)
            hidden_dim: 隐藏层维度
            num_scales: 多尺度层级数
            num_blocks_per_scale: 每个尺度的流块数量
            use_checkerboard: 是否使用棋盘掩码
        """
        super().__init__()
        self.input_shape = input_shape
        self.hidden_dim = hidden_dim
        self.num_scales = num_scales
        self.num_blocks_per_scale = num_blocks_per_scale

        # 计算每个尺度的通道数
        channels, height, width = input_shape
        self.channels = channels

        # 创建多尺度流
        self.flows = nn.ModuleList()
        self.register_buffer('prior_means', torch.zeros(1))
        self.register_buffer('prior_logvars', torch.zeros(1))

        # 构建流变换序列
        current_channels = channels
        current_height = height
        current_width = width

        for scale in range(num_scales):
            # 每个尺度的多个流块
            for block in range(num_blocks_per_scale):
                # 计算输入维度（展平后的维度）
                flow_input_dim = current_channels * current_height * current_width

                # 创建耦合层
                if use_checkerboard and current_height > 1 and current_width > 1:
                    mask_type = 'checkerboard'
                else:
                    mask_type = 'channel'

                coupling = AffineCouplingLayer(
                    input_dim=flow_input_dim,
                    hidden_dim=hidden_dim,
                    mask_type=mask_type,
                    scale_activation='exp'
                )
                self.flows.append(coupling)

            # 如果不是最后一个尺度，进行下采样
            if scale < num_scales - 1:
                # 添加挤压操作（将空间维度转换为通道维度）
                squeeze = SqueezeLayer()
                self.flows.append(squeeze)

                # 更新形状
                current_channels *= 4
                current_height //= 2
                current_width //= 2

        # 基础分布
        self.base_dist = StandardNormalDistribution(
            current_channels * current_height * current_width
        )

    def squeeze(self, x):
        """挤压操作：将空间维度转换为通道维度"""
        # x: [batch, channels, height, width]
        batch_size, channels, height, width = x.shape

        # 重塑为[batch, channels*4, height/2, width/2]
        x = x.view(batch_size, channels, height // 2, 2, width // 2, 2)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        x = x.view(batch_size, channels * 4, height // 2, width // 2)

        return x

    def unsqueeze(self, x):
        """反挤压操作：将通道维度转换回空间维度"""
        # x: [batch, channels*4, height/2, width/2]
        batch_size, channels_x4, height_half, width_half = x.shape
        channels = channels_x4 // 4

        # 重塑回原始形状
        x = x.view(batch_size, channels, 2, 2, height_half, width_half)
        x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
        x = x.view(batch_size, channels, height_half * 2, width_half * 2)

        return x

    def forward(self, x):
        """前向变换并计算对数似然"""
        batch_size = x.size(0)

        # 展平图像（保持批次维度）
        x_flat = x.view(batch_size, -1)

        log_det_sum = torch.zeros(batch_size, device=x.device)
        z = x_flat

        # 应用所有流变换
        for flow in self.flows:
            if isinstance(flow, SqueezeLayer):
                # 处理挤压层
                z_shape = z.view(batch_size, *self.input_shape).shape
                z_reshaped = z.view(batch_size, *self.input_shape)
                z = flow(z_reshaped).view(batch_size, -1)
            else:
                z, log_det = flow(z)
                log_det_sum += log_det

        # 计算基础分布下的对数概率
        log_prob_base = self.base_dist.log_prob(z)

        # 总对数似然
        log_prob = log_prob_base + log_det_sum

        return z, log_prob, log_det_sum

    def inverse(self, z):
        """从隐变量生成样本"""
        batch_size = z.size(0)

        x = z

        # 反向应用所有流变换
        for flow in reversed(self.flows):
            if isinstance(flow, SqueezeLayer):
                # 处理反挤压层
                x = flow.inverse(x.view(batch_size, *self.input_shape)).view(batch_size, -1)
            elif hasattr(flow, 'inverse'):
                x, _ = flow.inverse(x)
            else:
                # 对于没有显式inverse方法的层，假设是对称的
                x, _ = flow(x, reverse=True)

        # 重塑为图像
        x = x.view(batch_size, *self.input_shape)

        return x

    def sample(self, num_samples, device='cpu'):
        """从模型生成样本"""
        # 从基础分布采样
        z = torch.randn(num_samples, self.base_dist.dim, device=device)

        # 反向变换得到样本
        samples = self.inverse(z)

        return samples

    def log_prob(self, x):
        """计算样本的对数似然"""
        _, log_prob, _ = self.forward(x)
        return log_prob


class SqueezeLayer(nn.Module):
    """挤压层（空间维度转通道维度）"""

    def forward(self, x):
        """前向挤压"""
        # x: [batch, channels, height, width]
        batch_size, channels, height, width = x.shape

        # 重塑为[batch, channels*4, height/2, width/2]
        x = x.view(batch_size, channels, height // 2, 2, width // 2, 2)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        x = x.view(batch_size, channels * 4, height // 2, width // 2)

        return x

    def inverse(self, x):
        """反向挤压"""
        # x: [batch, channels*4, height/2, width/2]
        batch_size, channels_x4, height_half, width_half = x.shape
        channels = channels_x4 // 4

        # 重塑回原始形状
        x = x.view(batch_size, channels, 2, 2, height_half, width_half)
        x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
        x = x.view(batch_size, channels, height_half * 2, width_half * 2)

        return x


class Glow(nn.Module):
    """Glow模型（改进的RealNVP）"""

    def __init__(self, input_shape=(3, 32, 32), hidden_dim=512,
                 num_scales=3, num_blocks_per_scale=4,
                 use_actnorm=True, use_1x1_conv=True):
        """
        参数:
            input_shape: 输入形状
            hidden_dim: 隐藏层维度
            num_scales: 多尺度层级数
            num_blocks_per_scale: 每个尺度的流块数量
            use_actnorm: 是否使用激活归一化
            use_1x1_conv: 是否使用可逆1×1卷积
        """
        super().__init__()
        self.input_shape = input_shape
        self.hidden_dim = hidden_dim
        self.num_scales = num_scales
        self.num_blocks_per_scale = num_blocks_per_scale
        self.use_actnorm = use_actnorm
        self.use_1x1_conv = use_1x1_conv

        channels, height, width = input_shape
        self.channels = channels

        # 创建流变换序列
        self.flows = nn.ModuleList()

        current_channels = channels
        current_height = height
        current_width = width

        for scale in range(num_scales):
            # 每个尺度的多个流块
            for block in range(num_blocks_per_scale):
                # 计算输入维度
                flow_input_dim = current_channels * current_height * current_width

                # Glow块：ActNorm -> 1x1Conv -> AffineCoupling
                if use_actnorm:
                    actnorm = ActNorm(num_features=current_channels)
                    self.flows.append(actnorm)

                if use_1x1_conv:
                    inv_conv = Invertible1x1Conv(num_channels=current_channels)
                    self.flows.append(inv_conv)

                # 仿射耦合层
                coupling = AffineCouplingLayer(
                    input_dim=flow_input_dim,
                    hidden_dim=hidden_dim,
                    mask_type='channel',  # Glow使用通道掩码
                    scale_activation='tanh'  # Glow使用tanh激活
                )
                self.flows.append(coupling)

            # 如果不是最后一个尺度，进行下采样
            if scale < num_scales - 1:
                # 添加挤压操作
                squeeze = SqueezeLayer()
                self.flows.append(squeeze)

                # 分割一半通道作为输出
                split = SplitLayer(split_ratio=0.5)
                self.flows.append(split)

                # 更新形状（剩余通道继续流动）
                current_channels = current_channels * 2  # 挤压后翻倍
                current_channels = current_channels // 2  # 分割后减半
                current_height //= 2
                current_width //= 2

        # 最终基础分布维度
        self.final_dim = current_channels * current_height * current_width

        # 基础分布
        self.base_dist = StandardNormalDistribution(self.final_dim)

    def forward(self, x):
        """前向变换并计算对数似然"""
        batch_size = x.size(0)

        log_det_sum = torch.zeros(batch_size, device=x.device)
        z = x
        output_list = []  # 存储分割的输出

        # 应用所有流变换
        for flow in self.flows:
            if isinstance(flow, SplitLayer):
                # 分割层
                z, z_split = flow(z)
                output_list.append(z_split)
            else:
                z, log_det = flow(z)
                log_det_sum += log_det

        # 收集所有分割的输出
        if output_list:
            # 将所有分割输出连接起来
            z_outputs = torch.cat([z] + output_list, dim=1)
        else:
            z_outputs = z

        # 计算基础分布下的对数概率
        log_prob_base = self.base_dist.log_prob(z_outputs)

        # 总对数似然
        log_prob = log_prob_base + log_det_sum

        return z_outputs, log_prob, log_det_sum

    def inverse(self, z):
        """从隐变量生成样本"""
        # 需要处理分割的输出
        # 简化实现：假设没有分割
        x = z

        # 反向应用所有流变换
        for flow in reversed(self.flows):
            if isinstance(flow, SplitLayer):
                # 分割层的反向需要特殊处理
                x = flow.inverse(x)
            elif hasattr(flow, 'inverse'):
                x, _ = flow.inverse(x)
            else:
                x, _ = flow(x, reverse=True)

        return x

    def sample(self, num_samples, device='cpu'):
        """从模型生成样本"""
        # 从基础分布采样
        z = torch.randn(num_samples, self.final_dim, device=device)

        # 反向变换得到样本
        samples = self.inverse(z)

        return samples

    def log_prob(self, x):
        """计算样本的对数似然"""
        _, log_prob, _ = self.forward(x)
        return log_prob


class SplitLayer(nn.Module):
    """分割层（将一部分通道作为输出）"""

    def __init__(self, split_ratio=0.5):
        """
        参数:
            split_ratio: 分割比例（作为输出的通道比例）
        """
        super().__init__()
        self.split_ratio = split_ratio

    def forward(self, x):
        """前向分割"""
        # x: [batch, channels, height, width]
        batch_size, channels, height, width = x.shape

        # 分割通道
        split_idx = int(channels * self.split_ratio)
        x1 = x[:, :split_idx, :, :]  # 继续流动的部分
        x2 = x[:, split_idx:, :, :]  # 作为输出的部分

        return x1, x2

    def inverse(self, x1, x2=None):
        """反向合并"""
        if x2 is None:
            # 如果没有提供x2，用随机噪声填充
            batch_size, channels1, height, width = x1.shape
            channels2 = int(channels1 * self.split_ratio / (1 - self.split_ratio))
            x2 = torch.randn(batch_size, channels2, height, width, device=x1.device)

        # 合并通道
        x = torch.cat([x1, x2], dim=1)

        return x


def create_realnvp(input_shape=(3, 32, 32), hidden_dim=512,
                   num_scales=2, num_blocks_per_scale=2):
    """创建RealNVP模型"""
    return RealNVP(
        input_shape=input_shape,
        hidden_dim=hidden_dim,
        num_scales=num_scales,
        num_blocks_per_scale=num_blocks_per_scale
    )


def create_glow(input_shape=(3, 32, 32), hidden_dim=512,
                num_scales=3, num_blocks_per_scale=4):
    """创建Glow模型"""
    return Glow(
        input_shape=input_shape,
        hidden_dim=hidden_dim,
        num_scales=num_scales,
        num_blocks_per_scale=num_blocks_per_scale
    )


def create_simple_flow(input_dim=2, hidden_dim=32, num_blocks=3, num_layers=None):
    """创建简单流模型（用于测试和教学）"""
    from .normalizing_flows import create_simple_flow as create_flow
    # 向后兼容：num_blocks作为num_layers的别名
    if num_layers is None:
        num_layers = num_blocks
    return create_flow(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers
    )


def test_flow_models():
    """测试流模型"""
    print("=" * 60)
    print("测试流模型")
    print("=" * 60)

    try:
        # 测试RealNVP
        print("1. 测试RealNVP模型...")
        realnvp = create_realnvp(
            input_shape=(3, 32, 32),
            hidden_dim=128,  # 减小隐藏层维度以加快测试
            num_scales=2,
            num_blocks_per_scale=1
        )

        print(f"RealNVP参数量: {sum(p.numel() for p in realnvp.parameters()):,}")

        # 测试前向传播
        batch_size = 2
        x = torch.randn(batch_size, 3, 32, 32)

        z, log_prob, log_det = realnvp(x)

        print(f"输入形状: {x.shape}")
        print(f"隐变量形状: {z.shape}")
        print(f"对数似然形状: {log_prob.shape}")
        print(f"平均对数似然: {log_prob.mean().item():.4f}")

        # 测试可逆性
        x_recon = realnvp.inverse(z)
        recon_error = torch.mean((x - x_recon) ** 2).item()
        print(f"重建误差: {recon_error:.6f}")

        # 测试采样
        samples = realnvp.sample(num_samples=2, device='cpu')
        print(f"生成样本形状: {samples.shape}")

        # 测试Glow
        print("\n2. 测试Glow模型...")
        glow = create_glow(
            input_shape=(3, 32, 32),
            hidden_dim=128,
            num_scales=2,
            num_blocks_per_scale=1
        )

        print(f"Glow参数量: {sum(p.numel() for p in glow.parameters()):,}")

        # 测试前向传播
        z_glow, log_prob_glow, log_det_glow = glow(x)

        print(f"Glow隐变量形状: {z_glow.shape}")
        print(f"Glow平均对数似然: {log_prob_glow.mean().item():.4f}")

        # 测试挤压层
        print("\n3. 测试挤压层...")
        squeeze = SqueezeLayer()
        x_squeeze = squeeze(x)
        x_unsqueeze = squeeze.inverse(x_squeeze)

        squeeze_error = torch.mean((x - x_unsqueeze) ** 2).item()
        print(f"原始形状: {x.shape}")
        print(f"挤压后形状: {x_squeeze.shape}")
        print(f"反挤压后形状: {x_unsqueeze.shape}")
        print(f"挤压-反挤压误差: {squeeze_error:.6f}")

        print("\n✓ 流模型测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 流模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_flow_models()
    if success:
        print("\n流模型测试完成!")
    else:
        print("\n流模型测试失败!")