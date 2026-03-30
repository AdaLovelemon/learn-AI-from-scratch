"""
U-Net架构实现。
用于扩散模型的去噪网络。
包含时间步嵌入、注意力机制和条件生成支持。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List, Union


class SinusoidalPositionEmbedding(nn.Module):
    """正弦位置编码（用于时间步嵌入）"""

    def __init__(self, dim: int):
        """
        参数:
            dim: 嵌入维度
        """
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        计算正弦位置编码

        参数:
            t: 时间步 [B]

        返回:
            emb: 位置编码 [B, dim]
        """
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

        # 如果dim是奇数，填充零
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)

        return emb


class TimeEmbedding(nn.Module):
    """时间步嵌入模块"""

    def __init__(self, dim: int, hidden_dim: Optional[int] = None):
        """
        参数:
            dim: 输出维度
            hidden_dim: 隐藏层维度（可选）
        """
        super().__init__()
        if hidden_dim is None:
            hidden_dim = dim * 4

        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(dim),
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        参数:
            t: 时间步 [B]

        返回:
            emb: 时间嵌入 [B, dim]
        """
        return self.time_embed(t)


class ConditionEmbedding(nn.Module):
    """条件嵌入模块（用于分类条件等）"""

    def __init__(self, num_classes: int, dim: int):
        """
        参数:
            num_classes: 类别数
            dim: 嵌入维度
        """
        super().__init__()
        self.embedding = nn.Embedding(num_classes, dim)

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        """
        参数:
            labels: 类别标签 [B]

        返回:
            emb: 条件嵌入 [B, dim]
        """
        return self.embedding(labels)


class ResidualBlock(nn.Module):
    """残差块（集成时间嵌入和条件嵌入）"""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int,
                 dropout: float = 0.1, num_groups: int = 32,
                 use_condition: bool = False, condition_dim: Optional[int] = None):
        """
        参数:
            in_channels: 输入通道数
            out_channels: 输出通道数
            time_dim: 时间嵌入维度
            dropout: dropout概率
            num_groups: GroupNorm的组数
            use_condition: 是否使用条件
            condition_dim: 条件嵌入维度
        """
        super().__init__()
        self.use_condition = use_condition

        # 第一个归一化和卷积
        self.norm1 = nn.GroupNorm(num_groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        # 时间嵌入投影
        self.time_emb_proj = nn.Linear(time_dim, out_channels)

        # 条件嵌入投影（如果使用）
        if use_condition and condition_dim is not None:
            self.cond_emb_proj = nn.Linear(condition_dim, out_channels)

        # 第二个归一化和卷积
        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        # 残差连接
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.residual_conv = nn.Identity()

        # 激活函数
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor,
                condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        参数:
            x: 输入特征 [B, C, H, W]
            t_emb: 时间嵌入 [B, time_dim]
            condition: 条件嵌入 [B, condition_dim]（可选）

        返回:
            out: 输出特征
        """
        residual = x

        # 第一个块
        h = self.norm1(x)
        h = self.activation(h)
        h = self.conv1(h)

        # 添加时间嵌入
        t_emb = self.time_emb_proj(self.activation(t_emb))
        h = h + t_emb[:, :, None, None]

        # 添加条件嵌入（如果使用）
        if self.use_condition and condition is not None:
            cond_emb = self.cond_emb_proj(self.activation(condition))
            h = h + cond_emb[:, :, None, None]

        # 第二个块
        h = self.norm2(h)
        h = self.activation(h)
        h = self.dropout(h)
        h = self.conv2(h)

        # 残差连接
        return h + self.residual_conv(residual)


class AttentionBlock(nn.Module):
    """注意力块（自注意力或交叉注意力）"""

    def __init__(self, channels: int, num_heads: int = 8,
                 use_cross_attention: bool = False, context_dim: Optional[int] = None):
        """
        参数:
            channels: 输入通道数
            num_heads: 注意力头数
            use_cross_attention: 是否使用交叉注意力
            context_dim: 上下文维度（交叉注意力时使用）
        """
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.use_cross_attention = use_cross_attention

        # 归一化层
        self.norm = nn.GroupNorm(32, channels)

        # 注意力层
        if use_cross_attention and context_dim is not None:
            # 交叉注意力
            self.q = nn.Linear(channels, channels)
            self.k = nn.Linear(context_dim, channels)
            self.v = nn.Linear(context_dim, channels)
        else:
            # 自注意力
            self.qkv = nn.Conv2d(channels, channels * 3, 1)

        self.proj_out = nn.Conv2d(channels, channels, 1)

        # 缩放因子
        self.scale = (channels // num_heads) ** -0.5

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        参数:
            x: 输入特征 [B, C, H, W]
            context: 上下文特征 [B, L, D]（交叉注意力时使用）

        返回:
            out: 输出特征
        """
        batch_size, channels, height, width = x.shape
        residual = x

        # 归一化
        h = self.norm(x)

        if self.use_cross_attention and context is not None:
            # 交叉注意力
            # 重塑为序列
            h_flat = h.view(batch_size, channels, -1).permute(0, 2, 1)  # [B, H*W, C]

            # 计算Q, K, V
            q = self.q(h_flat)  # [B, H*W, C]
            k = self.k(context)  # [B, L, C]
            v = self.v(context)  # [B, L, C]

            # 多头注意力
            q = q.view(batch_size, -1, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3)
            k = k.view(batch_size, -1, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3)
            v = v.view(batch_size, -1, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3)

            # 注意力计算
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = F.softmax(attn, dim=-1)

            # 注意力加权
            h = torch.matmul(attn, v)
            h = h.permute(0, 2, 1, 3).contiguous().view(batch_size, -1, channels)
            h = h.permute(0, 2, 1).view(batch_size, channels, height, width)

        else:
            # 自注意力
            qkv = self.qkv(h)
            q, k, v = qkv.chunk(3, dim=1)

            # 重塑为序列
            q = q.view(batch_size, self.num_heads, channels // self.num_heads, -1)
            k = k.view(batch_size, self.num_heads, channels // self.num_heads, -1)
            v = v.view(batch_size, self.num_heads, channels // self.num_heads, -1)

            # 注意力计算
            attn = torch.matmul(q.transpose(-2, -1), k) * self.scale
            attn = F.softmax(attn, dim=-1)

            # 注意力加权
            h = torch.matmul(v, attn.transpose(-2, -1))
            h = h.view(batch_size, channels, height, width)

        # 输出投影
        h = self.proj_out(h)

        return residual + h


class DownsampleBlock(nn.Module):
    """下采样块"""

    def __init__(self, channels: int, use_conv: bool = True):
        """
        参数:
            channels: 通道数
            use_conv: 是否使用卷积下采样（否则使用池化）
        """
        super().__init__()
        if use_conv:
            self.downsample = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        else:
            self.downsample = nn.AvgPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(x)


class UpsampleBlock(nn.Module):
    """上采样块"""

    def __init__(self, channels: int, use_conv: bool = True):
        """
        参数:
            channels: 通道数
            use_conv: 是否使用转置卷积（否则使用插值）
        """
        super().__init__()
        if use_conv:
            self.upsample = nn.ConvTranspose2d(channels, channels, 3, stride=2, padding=1, output_padding=1)
        else:
            self.upsample = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(channels, channels, 3, padding=1)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsample(x)


class UNet(nn.Module):
    """U-Net架构（用于扩散模型去噪）"""

    def __init__(self,
                 in_channels: int = 3,
                 model_channels: int = 64,
                 out_channels: int = 3,
                 num_res_blocks: int = 2,
                 attention_resolutions: Tuple[int, ...] = (16, 8),
                 dropout: float = 0.1,
                 channel_mult: Tuple[int, ...] = (1, 2, 4, 8),
                 num_heads: int = 8,
                 use_condition: bool = False,
                 num_classes: Optional[int] = None,
                 condition_dim: Optional[int] = None,
                 use_cross_attention: bool = False,
                 context_dim: Optional[int] = None):
        """
        参数:
            in_channels: 输入通道数
            model_channels: 基础通道数
            out_channels: 输出通道数
            num_res_blocks: 每个分辨率级别的残差块数
            attention_resolutions: 使用注意力的分辨率（如16表示在16×16分辨率使用注意力）
            dropout: dropout概率
            channel_mult: 通道倍数（每个分辨率级别）
            num_heads: 注意力头数
            use_condition: 是否使用条件
            num_classes: 类别数（如果使用分类条件）
            condition_dim: 条件嵌入维度
            use_cross_attention: 是否使用交叉注意力
            context_dim: 上下文维度（交叉注意力时使用）
        """
        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.dropout = dropout

        # 时间嵌入
        time_dim = model_channels * 4
        self.time_embed = TimeEmbedding(model_channels, time_dim)

        # 条件嵌入（如果需要）
        self.use_condition = use_condition
        if use_condition:
            if num_classes is not None:
                self.condition_embed = ConditionEmbedding(num_classes, condition_dim or model_channels)
                condition_dim = condition_dim or model_channels
            elif condition_dim is not None:
                self.condition_embed = nn.Identity()
            else:
                raise ValueError("使用条件时需要指定num_classes或condition_dim")

        # 输入投影
        self.input_conv = nn.Conv2d(in_channels, model_channels, 3, padding=1)

        # 计算分辨率级别
        ch = model_channels
        self.down_blocks = nn.ModuleList()
        input_block_chans = [ch]

        # 下采样路径
        down_levels = len(channel_mult)
        for level in range(down_levels):
            # 当前级别的通道数
            out_ch = model_channels * channel_mult[level]

            # 当前级别的残差块
            for _ in range(num_res_blocks):
                # 注意力设置
                use_attn = (ch in attention_resolutions)
                block = ResidualBlock(
                    ch, out_ch, time_dim, dropout,
                    use_condition=use_condition,
                    condition_dim=condition_dim if use_condition else None
                )
                self.down_blocks.append(block)

                # 添加注意力块
                if use_attn:
                    attn_block = AttentionBlock(
                        out_ch, num_heads,
                        use_cross_attention=use_cross_attention,
                        context_dim=context_dim
                    )
                    self.down_blocks.append(attn_block)

                ch = out_ch
                input_block_chans.append(ch)

            # 如果不是最后一个级别，添加下采样
            if level != down_levels - 1:
                downsample = DownsampleBlock(ch)
                self.down_blocks.append(downsample)
                input_block_chans.append(ch)

        # 中间块
        self.middle_block = nn.ModuleList([
            ResidualBlock(ch, ch, time_dim, dropout,
                         use_condition=use_condition,
                         condition_dim=condition_dim if use_condition else None),
            AttentionBlock(ch, num_heads,
                          use_cross_attention=use_cross_attention,
                          context_dim=context_dim),
            ResidualBlock(ch, ch, time_dim, dropout,
                         use_condition=use_condition,
                         condition_dim=condition_dim if use_condition else None)
        ])

        # 上采样路径
        self.up_blocks = nn.ModuleList()
        for level in reversed(range(down_levels)):
            # 当前级别的通道数
            out_ch = model_channels * channel_mult[level]

            # 当前级别的残差块
            for i in range(num_res_blocks + 1):
                # 跳跃连接
                skip_ch = input_block_chans.pop()

                # 注意力设置
                use_attn = (skip_ch in attention_resolutions)

                block = ResidualBlock(
                    ch + skip_ch, out_ch, time_dim, dropout,
                    use_condition=use_condition,
                    condition_dim=condition_dim if use_condition else None
                )
                self.up_blocks.append(block)

                # 添加注意力块
                if use_attn:
                    attn_block = AttentionBlock(
                        out_ch, num_heads,
                        use_cross_attention=use_cross_attention,
                        context_dim=context_dim
                    )
                    self.up_blocks.append(attn_block)

                ch = out_ch

            # 如果不是第一个级别，添加上采样
            if level != 0:
                upsample = UpsampleBlock(ch)
                self.up_blocks.append(upsample)

        # 输出层
        self.output_norm = nn.GroupNorm(32, ch)
        self.output_activation = nn.SiLU()
        self.output_conv = nn.Conv2d(ch, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                condition: Optional[torch.Tensor] = None,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        参数:
            x: 输入图像 [B, C, H, W]
            t: 时间步 [B]
            condition: 条件（如类别标签）[B] 或 [B, condition_dim]
            context: 上下文特征（交叉注意力）[B, L, D]

        返回:
            out: 输出 [B, out_channels, H, W]
        """
        # 时间嵌入
        t_emb = self.time_embed(t)

        # 条件嵌入（如果需要）
        if self.use_condition and condition is not None:
            if condition.dim() == 1:  # 类别标签
                condition = self.condition_embed(condition)
            # 否则假设已经是嵌入向量
        else:
            condition = None

        # 输入投影
        h = self.input_conv(x)
        hs = [h]

        # 下采样路径
        for module in self.down_blocks:
            if isinstance(module, ResidualBlock):
                h = module(h, t_emb, condition)
                hs.append(h)
            elif isinstance(module, AttentionBlock):
                h = module(h, context)
                hs.append(h)
            else:
                h = module(h)
                hs.append(h)

        # 中间块
        for module in self.middle_block:
            if isinstance(module, ResidualBlock):
                h = module(h, t_emb, condition)
            elif isinstance(module, AttentionBlock):
                h = module(h, context)

        # 上采样路径
        for module in self.up_blocks:
            if isinstance(module, ResidualBlock):
                # 跳跃连接
                skip = hs.pop()
                h = torch.cat([h, skip], dim=1)
                h = module(h, t_emb, condition)
            elif isinstance(module, AttentionBlock):
                h = module(h, context)
            else:
                h = module(h)

        # 输出层
        h = self.output_norm(h)
        h = self.output_activation(h)
        h = self.output_conv(h)

        return h


class ConditionalUNet(UNet):
    """条件U-Net（简化接口）"""

    def __init__(self, in_channels: int = 3, num_classes: int = 10,
                 base_channels: int = 64, **kwargs):
        """
        参数:
            in_channels: 输入通道数
            num_classes: 类别数
            base_channels: 基础通道数
        """
        super().__init__(
            in_channels=in_channels,
            model_channels=base_channels,
            out_channels=in_channels,
            use_condition=True,
            num_classes=num_classes,
            condition_dim=base_channels * 4,
            **kwargs
        )


class SimpleUNet(nn.Module):
    """简化U-Net（用于快速测试）"""

    def __init__(self, in_channels: int = 3, base_channels: int = 32):
        """
        参数:
            in_channels: 输入通道数
            base_channels: 基础通道数
        """
        super().__init__()
        self.time_embed = TimeEmbedding(base_channels)

        # 编码器
        self.encoder = nn.ModuleList([
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1),
            nn.ReLU(),
        ])

        # 中间层
        self.middle = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1),
            nn.ReLU(),
        )

        # 解码器
        self.decoder = nn.ModuleList([
            nn.ConvTranspose2d(base_channels * 2, base_channels, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(base_channels, in_channels, 3, padding=1),
        ])

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                condition: Optional[torch.Tensor] = None,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 时间嵌入（简化处理）
        t_emb = self.time_embed(t).mean(dim=1, keepdim=True).unsqueeze(-1)

        # 编码器
        h = x
        for layer in self.encoder:
            h = layer(h)

        # 添加时间信息
        h = h + t_emb

        # 中间层
        h = self.middle(h)

        # 解码器
        for layer in self.decoder:
            h = layer(h)

        return h


def create_unet(in_channels: int = 3, base_channels: int = 64,
                use_condition: bool = False, num_classes: Optional[int] = None,
                simple: bool = False) -> nn.Module:
    """
    创建U-Net模型

    参数:
        in_channels: 输入通道数
        base_channels: 基础通道数
        use_condition: 是否使用条件
        num_classes: 类别数（如果使用条件）
        simple: 是否使用简化版本

    返回:
        unet: U-Net模型
    """
    if simple:
        return SimpleUNet(in_channels, base_channels)

    if use_condition and num_classes is not None:
        return ConditionalUNet(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            channel_mult=(1, 2, 4),
            num_res_blocks=2,
            attention_resolutions=(16,),
            dropout=0.1
        )
    else:
        return UNet(
            in_channels=in_channels,
            model_channels=base_channels,
            out_channels=in_channels,
            channel_mult=(1, 2, 4),
            num_res_blocks=2,
            attention_resolutions=(16,),
            dropout=0.1,
            use_condition=use_condition,
            num_classes=num_classes
        )


def test_unet():
    """测试U-Net模型"""
    print("=" * 60)
    print("测试U-Net模型")
    print("=" * 60)

    try:
        # 测试简化U-Net
        print("1. 测试简化U-Net...")
        simple_unet = SimpleUNet(in_channels=3, base_channels=32)
        x = torch.randn(2, 3, 32, 32)
        t = torch.randint(0, 1000, (2,))
        output = simple_unet(x, t)
        print(f"输入形状: {x.shape}")
        print(f"输出形状: {output.shape}")
        print(f"参数量: {sum(p.numel() for p in simple_unet.parameters()):,}")

        # 测试标准U-Net
        print("\n2. 测试标准U-Net...")
        unet = create_unet(in_channels=3, base_channels=64, simple=False)
        output = unet(x, t)
        print(f"输出形状: {output.shape}")
        print(f"参数量: {sum(p.numel() for p in unet.parameters()):,}")

        # 测试条件U-Net
        print("\n3. 测试条件U-Net...")
        cond_unet = create_unet(in_channels=3, base_channels=64,
                               use_condition=True, num_classes=10)
        labels = torch.randint(0, 10, (2,))
        output = cond_unet(x, t, labels)
        print(f"输出形状: {output.shape}")
        print(f"参数量: {sum(p.numel() for p in cond_unet.parameters()):,}")

        # 测试时间嵌入
        print("\n4. 测试时间嵌入...")
        time_embed = TimeEmbedding(dim=128)
        t_emb = time_embed(t)
        print(f"时间步形状: {t.shape}")
        print(f"时间嵌入形状: {t_emb.shape}")

        # 测试注意力块
        print("\n5. 测试注意力块...")
        attn_block = AttentionBlock(channels=64, num_heads=8)
        x_attn = torch.randn(2, 64, 16, 16)
        output_attn = attn_block(x_attn)
        print(f"注意力输入形状: {x_attn.shape}")
        print(f"注意力输出形状: {output_attn.shape}")

        print("\n✓ U-Net模型测试通过")
        return True

    except Exception as e:
        print(f"\n✗ U-Net模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_unet()
    if success:
        print("\nU-Net模型测试完成!")
    else:
        print("\nU-Net模型测试失败!")