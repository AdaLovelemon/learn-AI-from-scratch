"""
标准化流（Normalizing Flows）基类和耦合层实现。
包含RealNVP、Glow等流模型的基础组件。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


class CouplingLayer(nn.Module):
    """耦合层基类"""

    def __init__(self, input_dim, hidden_dim, mask_type='checkerboard'):
        """
        参数:
            input_dim: 输入维度
            hidden_dim: 隐藏层维度
            mask_type: 掩码类型，'checkerboard'或'channel'
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.mask_type = mask_type

        # 创建掩码
        self.register_buffer('mask', self._create_mask(input_dim, mask_type))

    def _create_mask(self, input_dim, mask_type):
        """创建掩码"""
        if mask_type == 'checkerboard':
            # 棋盘掩码，适用于图像
            mask = torch.arange(input_dim) % 2
            return mask.float()
        elif mask_type == 'channel':
            # 通道掩码，适用于图像（通道维度）
            # 这里简化处理，实际需要根据输入形状调整
            mask = torch.ones(input_dim)
            mask[:input_dim // 2] = 0
            return mask.float()
        else:
            raise ValueError(f"未知掩码类型: {mask_type}")

    def split_input(self, x):
        """根据掩码分割输入"""
        mask = self.mask.to(x.device)
        x1 = x * (1 - mask).unsqueeze(0)
        x2 = x * mask.unsqueeze(0)
        return x1, x2, mask

    def forward(self, x):
        """前向变换：x -> y"""
        raise NotImplementedError

    def inverse(self, y):
        """反向变换：y -> x"""
        raise NotImplementedError


class AffineCouplingLayer(CouplingLayer):
    """仿射耦合层（RealNVP）"""

    def __init__(self, input_dim, hidden_dim, mask_type='checkerboard',
                 scale_activation='tanh'):
        """
        参数:
            input_dim: 输入维度
            hidden_dim: 隐藏层维度
            mask_type: 掩码类型
            scale_activation: 尺度激活函数，'tanh'或'exp'
        """
        super().__init__(input_dim, hidden_dim, mask_type)
        self.scale_activation = scale_activation

        # 条件网络（预测尺度和偏移）
        # 输入：保留部分（x1），输出：应用于变换部分（x2）的尺度和偏移
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim * 2)  # 输出尺度和偏移
        )

        # 初始化最后一层为零，使得初始变换接近恒等映射
        self.net[-1].weight.data.zero_()
        self.net[-1].bias.data.zero_()

    def _get_scale_and_shift(self, x1):
        """从条件网络获取尺度和偏移"""
        output = self.net(x1)
        scale, shift = output.chunk(2, dim=-1)

        if self.scale_activation == 'tanh':
            scale = torch.tanh(scale)
        elif self.scale_activation == 'exp':
            scale = torch.exp(scale)
        else:
            raise ValueError(f"未知尺度激活函数: {self.scale_activation}")

        return scale, shift

    def forward(self, x):
        """前向变换：x -> y"""
        x1, x2, mask = self.split_input(x)

        # 计算尺度和偏移
        scale, shift = self._get_scale_and_shift(x1)

        # 应用仿射变换到x2
        y2 = x2 * torch.exp(scale) + shift
        y1 = x1

        # 合并结果
        y = y1 * (1 - mask).unsqueeze(0) + y2 * mask.unsqueeze(0)

        # 计算对数雅可比行列式
        # log|det(dy/dx)| = sum(scale)
        log_det = torch.sum(scale * mask.unsqueeze(0), dim=-1)

        return y, log_det

    def inverse(self, y):
        """反向变换：y -> x"""
        y1, y2, mask = self.split_input(y)

        # 计算尺度和偏移（基于y1）
        scale, shift = self._get_scale_and_shift(y1)

        # 反向仿射变换
        x2 = (y2 - shift) * torch.exp(-scale)
        x1 = y1

        # 合并结果
        x = x1 * (1 - mask).unsqueeze(0) + x2 * mask.unsqueeze(0)

        # 对数雅可比行列式（反向变换为负值）
        log_det = -torch.sum(scale * mask.unsqueeze(0), dim=-1)

        return x, log_det


class AdditiveCouplingLayer(CouplingLayer):
    """加性耦合层（NICE）"""

    def __init__(self, input_dim, hidden_dim, mask_type='checkerboard'):
        """
        参数:
            input_dim: 输入维度
            hidden_dim: 隐藏层维度
            mask_type: 掩码类型
        """
        super().__init__(input_dim, hidden_dim, mask_type)

        # 条件网络（预测偏移）
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

        # 初始化最后一层为零
        self.net[-1].weight.data.zero_()
        self.net[-1].bias.data.zero_()

    def forward(self, x):
        """前向变换：x -> y"""
        x1, x2, mask = self.split_input(x)

        # 计算偏移
        shift = self.net(x1)

        # 应用加性变换
        y2 = x2 + shift
        y1 = x1

        # 合并结果
        y = y1 * (1 - mask).unsqueeze(0) + y2 * mask.unsqueeze(0)

        # 加性变换的雅可比行列式为1，对数行列式为0
        log_det = torch.zeros(x.size(0), device=x.device)

        return y, log_det

    def inverse(self, y):
        """反向变换：y -> x"""
        y1, y2, mask = self.split_input(y)

        # 计算偏移
        shift = self.net(y1)

        # 反向加性变换
        x2 = y2 - shift
        x1 = y1

        # 合并结果
        x = x1 * (1 - mask).unsqueeze(0) + x2 * mask.unsqueeze(0)

        # 对数雅可比行列式为0
        log_det = torch.zeros(y.size(0), device=y.device)

        return x, log_det


class ActNorm(nn.Module):
    """激活归一化（Glow）"""

    def __init__(self, num_features, eps=1e-6):
        """
        参数:
            num_features: 特征数量
            eps: 数值稳定性常数
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps

        # 尺度和偏移参数
        self.scale = nn.Parameter(torch.zeros(1, num_features, 1, 1))
        self.shift = nn.Parameter(torch.zeros(1, num_features, 1, 1))

        self.register_buffer('initialized', torch.tensor(False))

    def initialize(self, x):
        """用第一批数据初始化参数"""
        if not self.initialized:
            with torch.no_grad():
                # 计算均值和标准差
                flatten = x.transpose(0, 1).contiguous().view(x.shape[1], -1)
                mean = flatten.mean(1).view(1, -1, 1, 1)
                std = flatten.std(1).view(1, -1, 1, 1)

                # 初始化参数
                self.scale.data = -torch.log(std + self.eps)
                self.shift.data = -mean / (std + self.eps)

                self.initialized.data = torch.tensor(True)

    def forward(self, x, reverse=False):
        """
        前向或反向变换

        参数:
            x: 输入
            reverse: 是否进行反向变换

        返回:
            transformed: 变换后的张量
            log_det: 对数雅可比行列式
        """
        # 确保参数已初始化
        if not self.initialized:
            self.initialize(x)

        if not reverse:
            # 前向变换：归一化
            y = x * torch.exp(self.scale) + self.shift
            log_det = torch.sum(self.scale) * x.shape[2] * x.shape[3]
        else:
            # 反向变换：反归一化
            y = (x - self.shift) * torch.exp(-self.scale)
            log_det = -torch.sum(self.scale) * x.shape[2] * x.shape[3]

        return y, log_det


class Invertible1x1Conv(nn.Module):
    """可逆1×1卷积（Glow）"""

    def __init__(self, num_channels):
        """
        参数:
            num_channels: 通道数
        """
        super().__init__()
        self.num_channels = num_channels

        # 初始化随机正交矩阵
        w_init = torch.qr(torch.randn(num_channels, num_channels))[0]
        self.weight = nn.Parameter(w_init)

    def forward(self, x, reverse=False):
        """
        前向或反向变换

        参数:
            x: 输入 [batch_size, channels, height, width]
            reverse: 是否进行反向变换

        返回:
            transformed: 变换后的张量
            log_det: 对数雅可比行列式
        """
        batch_size, channels, height, width = x.shape

        # 重塑为[batch_size, height*width, channels]
        x_reshaped = x.permute(0, 2, 3, 1).reshape(-1, channels)

        if not reverse:
            # 前向变换：y = x * W^T
            y_reshaped = torch.matmul(x_reshaped, self.weight.t())
            log_det = height * width * torch.slogdet(self.weight)[1]
        else:
            # 反向变换：x = y * W^{-T}
            weight_inv = torch.inverse(self.weight)
            y_reshaped = torch.matmul(x_reshaped, weight_inv.t())
            log_det = -height * width * torch.slogdet(self.weight)[1]

        # 重塑回原始形状
        y = y_reshaped.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2)

        return y, log_det


class NormalizingFlow(nn.Module):
    """标准化流模型基类"""

    def __init__(self, base_dist, flows):
        """
        参数:
            base_dist: 基础分布（通常是标准正态分布）
            flows: 流变换序列
        """
        super().__init__()
        self.base_dist = base_dist
        self.flows = nn.ModuleList(flows)

    def forward(self, x):
        """前向变换并计算对数似然"""
        log_det_sum = torch.zeros(x.size(0), device=x.device)
        z = x

        # 应用所有流变换
        for flow in self.flows:
            z, log_det = flow(z)
            log_det_sum += log_det

        # 计算基础分布下的对数概率
        log_prob_base = self.base_dist.log_prob(z)

        # 变量变换公式：log p(x) = log p(z) + log|det(dz/dx)|
        log_prob = log_prob_base + log_det_sum

        return z, log_prob, log_det_sum

    def inverse(self, z):
        """从隐变量生成样本"""
        x = z

        # 反向应用所有流变换
        for flow in reversed(self.flows):
            if hasattr(flow, 'inverse'):
                x, _ = flow.inverse(x)
            else:
                # 对于没有显式inverse方法的层，假设是对称的
                x, _ = flow(x, reverse=True)

        return x

    def sample(self, num_samples, device='cpu'):
        """从模型生成样本"""
        # 从基础分布采样
        z = self.base_dist.sample((num_samples,)).to(device)

        # 反向变换得到样本
        samples = self.inverse(z)

        return samples

    def log_prob(self, x):
        """计算样本的对数似然"""
        _, log_prob, _ = self.forward(x)
        return log_prob


class StandardNormalDistribution:
    """标准正态分布"""

    def __init__(self, dim):
        self.dim = dim

    def log_prob(self, x):
        """计算对数概率密度"""
        # log N(x; 0, I) = -0.5 * (dim*log(2π) + ||x||^2)
        log_z = -0.5 * self.dim * math.log(2 * math.pi)
        log_prob = log_z - 0.5 * torch.sum(x ** 2, dim=-1)
        return log_prob

    def sample(self, sample_shape):
        """采样"""
        return torch.randn(*sample_shape, self.dim)


def create_simple_flow(input_dim=2, hidden_dim=32, num_layers=4):
    """创建简单的标准化流模型（用于2D分布）"""
    # 基础分布
    base_dist = StandardNormalDistribution(input_dim)

    # 创建流变换序列
    flows = []
    for i in range(num_layers):
        # 交替使用两种掩码
        mask_type = 'checkerboard' if i % 2 == 0 else 'channel'
        flow = AffineCouplingLayer(input_dim, hidden_dim, mask_type)
        flows.append(flow)

    # 创建流模型
    model = NormalizingFlow(base_dist, flows)

    return model


def test_normalizing_flows():
    """测试标准化流模型"""
    print("=" * 60)
    print("测试标准化流模型")
    print("=" * 60)

    try:
        # 测试仿射耦合层
        print("1. 测试仿射耦合层...")
        batch_size = 4
        input_dim = 10

        layer = AffineCouplingLayer(input_dim, hidden_dim=32)
        x = torch.randn(batch_size, input_dim)

        # 前向变换
        y, log_det_forward = layer(x)
        print(f"输入形状: {x.shape}")
        print(f"输出形状: {y.shape}")
        print(f"前向对数行列式: {log_det_forward.shape}")

        # 反向变换
        x_recon, log_det_inverse = layer.inverse(y)
        print(f"重建输入形状: {x_recon.shape}")
        print(f"反向对数行列式: {log_det_inverse.shape}")

        # 检查可逆性
        recon_error = torch.mean((x - x_recon) ** 2).item()
        print(f"重建误差: {recon_error:.6f}")

        # 测试加性耦合层
        print("\n2. 测试加性耦合层...")
        add_layer = AdditiveCouplingLayer(input_dim, hidden_dim=32)
        y_add, log_det_add = add_layer(x)
        x_recon_add, _ = add_layer.inverse(y_add)

        recon_error_add = torch.mean((x - x_recon_add) ** 2).item()
        print(f"加性层重建误差: {recon_error_add:.6f}")

        # 测试激活归一化
        print("\n3. 测试激活归一化...")
        actnorm = ActNorm(num_features=3)
        x_img = torch.randn(batch_size, 3, 8, 8)

        y_act, log_det_act = actnorm(x_img)
        x_recon_act, _ = actnorm(y_act, reverse=True)

        recon_error_act = torch.mean((x_img - x_recon_act) ** 2).item()
        print(f"激活归一化重建误差: {recon_error_act:.6f}")

        # 测试可逆1×1卷积
        print("\n4. 测试可逆1×1卷积...")
        inv_conv = Invertible1x1Conv(num_channels=3)
        y_conv, log_det_conv = inv_conv(x_img)
        x_recon_conv, _ = inv_conv(y_conv, reverse=True)

        recon_error_conv = torch.mean((x_img - x_recon_conv) ** 2).item()
        print(f"可逆卷积重建误差: {recon_error_conv:.6f}")

        # 测试完整流模型
        print("\n5. 测试完整流模型...")
        flow_model = create_simple_flow(input_dim=2, hidden_dim=16, num_layers=3)

        x_test = torch.randn(batch_size, 2)
        z, log_prob, log_det = flow_model(x_test)

        print(f"输入形状: {x_test.shape}")
        print(f"隐变量形状: {z.shape}")
        print(f"对数似然形状: {log_prob.shape}")
        print(f"平均对数似然: {log_prob.mean().item():.4f}")

        # 测试采样
        samples = flow_model.sample(num_samples=3, device='cpu')
        print(f"生成样本形状: {samples.shape}")

        print("\n✓ 标准化流模型测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 标准化流模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_normalizing_flows()
    if success:
        print("\n标准化流模型测试完成!")
    else:
        print("\n标准化流模型测试失败!")