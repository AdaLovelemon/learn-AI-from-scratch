"""
深度卷积GAN（DCGAN）模型实现。
包含卷积生成器和卷积判别器。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DCGANGenerator(nn.Module):
    """DCGAN生成器（转置卷积）"""

    def __init__(self, noise_dim=100, ngf=64, nc=3, img_size=64):
        """
        参数:
            noise_dim: 噪声向量维度
            ngf: 生成器特征图数量基数
            nc: 输出通道数（3为RGB）
            img_size: 输出图像尺寸
        """
        super().__init__()
        self.noise_dim = noise_dim
        self.ngf = ngf
        self.nc = nc
        self.img_size = img_size

        # 计算初始特征图大小
        # 对于64x64图像，输入为100维噪声，经过4层转置卷积
        # 公式: output_size = (input_size - 1) * stride - 2 * padding + kernel_size + output_padding
        # 通常使用kernel=4, stride=2, padding=1

        # 初始全连接层，将噪声投影到特征图
        self.init_size = img_size // 16  # 经过4层2倍上采样
        self.init_channels = ngf * 16  # 初始通道数

        self.fc = nn.Linear(noise_dim, self.init_channels * self.init_size * self.init_size)
        self.bn_fc = nn.BatchNorm1d(self.init_channels * self.init_size * self.init_size)

        # 转置卷积层
        self.conv_blocks = nn.ModuleList([
            # 层1: (ngf*16, init_size, init_size) -> (ngf*8, init_size*2, init_size*2)
            nn.Sequential(
                nn.ConvTranspose2d(self.init_channels, ngf * 8, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf * 8),
                nn.ReLU(True)
            ),
            # 层2: (ngf*8, init_size*2, init_size*2) -> (ngf*4, init_size*4, init_size*4)
            nn.Sequential(
                nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf * 4),
                nn.ReLU(True)
            ),
            # 层3: (ngf*4, init_size*4, init_size*4) -> (ngf*2, init_size*8, init_size*8)
            nn.Sequential(
                nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ngf * 2),
                nn.ReLU(True)
            ),
            # 层4: (ngf*2, init_size*8, init_size*8) -> (nc, img_size, img_size)
            nn.Sequential(
                nn.ConvTranspose2d(ngf * 2, nc, 4, 2, 1, bias=False),
                nn.Tanh()  # 输出范围[-1, 1]
            )
        ])

    def forward(self, z):
        """
        前向传播

        参数:
            z: 噪声向量 [batch_size, noise_dim]

        返回:
            generated: 生成的图像 [batch_size, nc, img_size, img_size]
        """
        batch_size = z.size(0)

        # 通过全连接层并reshape
        x = self.fc(z)
        x = self.bn_fc(x)
        x = x.view(batch_size, self.init_channels, self.init_size, self.init_size)
        x = F.relu(x)

        # 通过转置卷积层
        for conv_block in self.conv_blocks:
            x = conv_block(x)

        return x

    def generate(self, num_samples, device='cpu'):
        """
        生成样本

        参数:
            num_samples: 生成样本数量
            device: 设备

        返回:
            generated: 生成的样本
        """
        z = torch.randn(num_samples, self.noise_dim, device=device)
        return self.forward(z)


class DCGANDiscriminator(nn.Module):
    """DCGAN判别器（卷积网络）"""

    def __init__(self, nc=3, ndf=64, img_size=64):
        """
        参数:
            nc: 输入通道数（3为RGB）
            ndf: 判别器特征图数量基数
            img_size: 输入图像尺寸
        """
        super().__init__()
        self.nc = nc
        self.ndf = ndf
        self.img_size = img_size

        # 卷积层
        self.conv_blocks = nn.ModuleList([
            # 层1: (nc, img_size, img_size) -> (ndf, img_size/2, img_size/2)
            nn.Sequential(
                nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout2d(0.2)
            ),
            # 层2: (ndf, img_size/2, img_size/2) -> (ndf*2, img_size/4, img_size/4)
            nn.Sequential(
                nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf * 2),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout2d(0.2)
            ),
            # 层3: (ndf*2, img_size/4, img_size/4) -> (ndf*4, img_size/8, img_size/8)
            nn.Sequential(
                nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf * 4),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout2d(0.2)
            ),
            # 层4: (ndf*4, img_size/8, img_size/8) -> (ndf*8, img_size/16, img_size/16)
            nn.Sequential(
                nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
                nn.BatchNorm2d(ndf * 8),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout2d(0.2)
            )
        ])

        # 计算最终特征图大小
        final_size = img_size // 16
        self.fc = nn.Linear(ndf * 8 * final_size * final_size, 1)

    def forward(self, img):
        """
        前向传播

        参数:
            img: 输入图像 [batch_size, nc, img_size, img_size]

        返回:
            validity: 真实性概率 [batch_size, 1]
        """
        x = img

        # 通过卷积层
        for conv_block in self.conv_blocks:
            x = conv_block(x)

        # 展平
        batch_size = x.size(0)
        x = x.view(batch_size, -1)

        # 全连接层
        x = self.fc(x)
        validity = torch.sigmoid(x)

        return validity

    def extract_features(self, img):
        """
        提取特征（用于特征匹配等任务）

        参数:
            img: 输入图像

        返回:
            features: 中间特征
        """
        features = []
        x = img

        for conv_block in self.conv_blocks:
            x = conv_block(x)
            features.append(x)

        return features


class DCGAN(nn.Module):
    """DCGAN完整模型"""

    def __init__(self, noise_dim=100, ngf=64, ndf=64, nc=3, img_size=64):
        """
        参数:
            noise_dim: 噪声向量维度
            ngf: 生成器特征图数量基数
            ndf: 判别器特征图数量基数
            nc: 通道数
            img_size: 图像尺寸
        """
        super().__init__()

        self.generator = DCGANGenerator(
            noise_dim=noise_dim,
            ngf=ngf,
            nc=nc,
            img_size=img_size
        )

        self.discriminator = DCGANDiscriminator(
            nc=nc,
            ndf=ndf,
            img_size=img_size
        )

        self.noise_dim = noise_dim
        self.nc = nc
        self.img_size = img_size

    def forward(self, z):
        """
        前向传播（生成）

        参数:
            z: 噪声向量

        返回:
            generated: 生成的图像
        """
        return self.generator(z)

    def discriminate(self, img):
        """
        判别输入

        参数:
            img: 输入图像

        返回:
            validity: 真实性概率
        """
        return self.discriminator(img)

    def generate(self, num_samples, device='cpu'):
        """
        生成样本

        参数:
            num_samples: 生成样本数量
            device: 设备

        返回:
            generated: 生成的样本
        """
        return self.generator.generate(num_samples, device)


def create_dcgan(noise_dim=100, ngf=64, ndf=64, nc=3, img_size=64):
    """创建DCGAN模型"""
    return DCGAN(
        noise_dim=noise_dim,
        ngf=ngf,
        ndf=ndf,
        nc=nc,
        img_size=img_size
    )


class SpectralNorm(nn.Module):
    """谱归一化（用于稳定训练）"""

    def __init__(self, module, name='weight', power_iterations=1):
        """
        参数:
            module: 要归一化的模块（如Conv2d, Linear）
            name: 参数名
            power_iterations: 幂迭代次数
        """
        super().__init__()
        self.module = module
        self.name = name
        self.power_iterations = power_iterations

        if not self._made_params():
            self._make_params()

    def _update_u_v(self):
        """更新u和v向量（幂迭代法）"""
        w = getattr(self.module, self.name + '_orig')
        u = getattr(self.module, self.name + '_u')
        v = getattr(self.module, self.name + '_v')

        # 幂迭代
        for _ in range(self.power_iterations):
            v.data = F.normalize(torch.mv(w.view(w.size(0), -1).t(), u), dim=0)
            u.data = F.normalize(torch.mv(w.view(w.size(0), -1), v), dim=0)

        # 计算谱范数
        sigma = torch.dot(u, torch.mv(w.view(w.size(0), -1), v))
        setattr(self.module, self.name, w / sigma.expand_as(w))

    def _made_params(self):
        """检查参数是否已创建"""
        return hasattr(self.module, self.name + '_orig')

    def _make_params(self):
        """创建参数"""
        w = getattr(self.module, self.name)

        # 保存原始权重
        del self.module._parameters[self.name]
        self.module.register_parameter(self.name + '_orig', nn.Parameter(w.data))

        # 创建u和v向量
        w_mat = w.view(w.size(0), -1)
        u = nn.Parameter(F.normalize(w_mat.new_empty(w.size(0)).normal_(0, 1), dim=0))
        v = nn.Parameter(F.normalize(w_mat.new_empty(w.size(1)).normal_(0, 1), dim=0))
        self.module.register_parameter(self.name + '_u', u)
        self.module.register_parameter(self.name + '_v', v)

    def forward(self, *args):
        """前向传播"""
        self._update_u_v()
        return self.module(*args)


def spectral_norm(module, name='weight', power_iterations=1):
    """应用谱归一化到模块"""
    return SpectralNorm(module, name, power_iterations)


def test_dcgan():
    """测试DCGAN模型"""
    print("=" * 60)
    print("测试DCGAN模型")
    print("=" * 60)

    try:
        # 创建模型
        print("1. 创建DCGAN模型...")
        dcgan = create_dcgan(
            noise_dim=100,
            ngf=64,
            ndf=64,
            nc=3,
            img_size=64
        )

        print(f"生成器参数量: {sum(p.numel() for p in dcgan.generator.parameters()):,}")
        print(f"判别器参数量: {sum(p.numel() for p in dcgan.discriminator.parameters()):,}")

        # 测试前向传播
        print("\n2. 测试前向传播...")
        batch_size = 4
        noise = torch.randn(batch_size, 100)

        generated = dcgan(noise)
        print(f"噪声形状: {noise.shape}")
        print(f"生成图像形状: {generated.shape}")

        # 测试判别器
        validity = dcgan.discriminate(generated)
        print(f"判别器输出形状: {validity.shape}")
        print(f"判别器输出范围: [{validity.min():.4f}, {validity.max():.4f}]")

        # 测试生成样本
        print("\n3. 测试生成样本...")
        samples = dcgan.generate(num_samples=3, device='cpu')
        print(f"生成样本形状: {samples.shape}")

        # 测试特征提取
        print("\n4. 测试特征提取...")
        features = dcgan.discriminator.extract_features(generated)
        print(f"特征层数: {len(features)}")
        for i, feat in enumerate(features):
            print(f"  层 {i+1} 形状: {feat.shape}")

        # 测试谱归一化
        print("\n5. 测试谱归一化...")
        conv_layer = nn.Conv2d(3, 64, 3, 1, 1)
        sn_conv = spectral_norm(conv_layer)

        test_input = torch.randn(2, 3, 32, 32)
        output = sn_conv(test_input)
        print(f"输入形状: {test_input.shape}")
        print(f"输出形状: {output.shape}")
        print(f"谱归一化权重形状: {sn_conv.module.weight_orig.shape}")

        print("\n✓ DCGAN模型测试通过")
        return True

    except Exception as e:
        print(f"\n✗ DCGAN模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_dcgan()
    if success:
        print("\nDCGAN模型测试完成!")
    else:
        print("\nDCGAN模型测试失败!")