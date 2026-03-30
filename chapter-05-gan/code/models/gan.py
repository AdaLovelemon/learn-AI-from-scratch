"""
标准GAN模型实现。
包含生成器、判别器和完整GAN模型。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    """标准GAN生成器（全连接网络）"""

    def __init__(self, noise_dim=100, hidden_dim=256, output_dim=784):
        """
        参数:
            noise_dim: 噪声向量维度
            hidden_dim: 隐藏层维度
            output_dim: 输出维度（例如28x28=784）
        """
        super().__init__()
        self.noise_dim = noise_dim

        self.fc1 = nn.Linear(noise_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        self.dropout = nn.Dropout(0.2)

    def forward(self, z):
        """
        前向传播

        参数:
            z: 噪声向量 [batch_size, noise_dim]

        返回:
            generated: 生成的图像 [batch_size, output_dim]
        """
        # 第一层
        x = self.fc1(z)
        x = self.bn1(x)
        x = F.leaky_relu(x, 0.2)
        x = self.dropout(x)

        # 第二层
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.leaky_relu(x, 0.2)
        x = self.dropout(x)

        # 输出层
        x = self.fc3(x)
        x = torch.tanh(x)  # 输出范围[-1, 1]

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


class Discriminator(nn.Module):
    """标准GAN判别器"""

    def __init__(self, input_dim=784, hidden_dim=256):
        """
        参数:
            input_dim: 输入维度（例如28x28=784）
            hidden_dim: 隐藏层维度
        """
        super().__init__()

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        """
        前向传播

        参数:
            x: 输入图像 [batch_size, input_dim]

        返回:
            validity: 真实性概率 [batch_size, 1]
        """
        # 第一层
        x = self.fc1(x)
        x = F.leaky_relu(x, 0.2)
        x = self.dropout(x)

        # 第二层
        x = self.fc2(x)
        x = F.leaky_relu(x, 0.2)
        x = self.dropout(x)

        # 输出层
        x = self.fc3(x)
        # 注意：标准GAN使用Sigmoid，但WGAN移除Sigmoid
        validity = torch.sigmoid(x)

        return validity


class GAN(nn.Module):
    """标准GAN完整模型"""

    def __init__(self, noise_dim=100, generator_hidden=256,
                 discriminator_hidden=256, output_dim=784):
        """
        参数:
            noise_dim: 噪声向量维度
            generator_hidden: 生成器隐藏层维度
            discriminator_hidden: 判别器隐藏层维度
            output_dim: 输出维度
        """
        super().__init__()

        self.generator = Generator(
            noise_dim=noise_dim,
            hidden_dim=generator_hidden,
            output_dim=output_dim
        )

        self.discriminator = Discriminator(
            input_dim=output_dim,
            hidden_dim=discriminator_hidden
        )

        self.noise_dim = noise_dim
        self.output_dim = output_dim

    def forward(self, z):
        """
        前向传播（生成）

        参数:
            z: 噪声向量

        返回:
            generated: 生成的图像
        """
        return self.generator(z)

    def discriminate(self, x):
        """
        判别输入

        参数:
            x: 输入图像

        返回:
            validity: 真实性概率
        """
        return self.discriminator(x)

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


def create_gan(noise_dim=100, generator_hidden=256,
               discriminator_hidden=256, output_dim=784):
    """创建标准GAN模型"""
    return GAN(
        noise_dim=noise_dim,
        generator_hidden=generator_hidden,
        discriminator_hidden=discriminator_hidden,
        output_dim=output_dim
    )


class GANLoss:
    """GAN损失函数"""

    def __init__(self, use_wasserstein=False, label_smoothing=0.0):
        """
        参数:
            use_wasserstein: 是否使用Wasserstein损失
            label_smoothing: 标签平滑系数
        """
        self.use_wasserstein = use_wasserstein
        self.label_smoothing = label_smoothing

        if use_wasserstein:
            # WGAN使用Wasserstein损失
            self.loss_fn = self._wasserstein_loss
        else:
            # 标准GAN使用二分类交叉熵
            self.loss_fn = nn.BCELoss()

    def _wasserstein_loss(self, predictions, targets):
        """Wasserstein损失（用于WGAN）"""
        return -torch.mean(predictions * targets)

    def _smooth_labels(self, labels):
        """标签平滑"""
        return labels * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

    def discriminator_loss(self, real_validity, fake_validity):
        """判别器损失"""
        if self.use_wasserstein:
            # WGAN判别器损失（批评器损失）
            real_loss = -torch.mean(real_validity)
            fake_loss = torch.mean(fake_validity)
            return real_loss + fake_loss
        else:
            # 标准GAN判别器损失
            batch_size = real_validity.size(0)

            # 真实标签（平滑处理）
            real_labels = torch.ones(batch_size, 1, device=real_validity.device)
            real_labels = self._smooth_labels(real_labels)

            # 伪造标签
            fake_labels = torch.zeros(batch_size, 1, device=fake_validity.device)

            real_loss = self.loss_fn(real_validity, real_labels)
            fake_loss = self.loss_fn(fake_validity, fake_labels)

            return (real_loss + fake_loss) / 2

    def generator_loss(self, fake_validity):
        """生成器损失"""
        if self.use_wasserstein:
            # WGAN生成器损失
            return -torch.mean(fake_validity)
        else:
            # 标准GAN生成器损失
            batch_size = fake_validity.size(0)
            labels = torch.ones(batch_size, 1, device=fake_validity.device)
            return self.loss_fn(fake_validity, labels)


def create_gan_loss(use_wasserstein=False, label_smoothing=0.0):
    """创建GAN损失函数"""
    return GANLoss(use_wasserstein=use_wasserstein, label_smoothing=label_smoothing)


def test_gan():
    """测试GAN模型"""
    print("=" * 60)
    print("测试标准GAN模型")
    print("=" * 60)

    try:
        # 创建模型
        print("1. 创建GAN模型...")
        gan = create_gan(
            noise_dim=100,
            generator_hidden=256,
            discriminator_hidden=256,
            output_dim=784  # 28x28
        )

        print(f"生成器参数量: {sum(p.numel() for p in gan.generator.parameters()):,}")
        print(f"判别器参数量: {sum(p.numel() for p in gan.discriminator.parameters()):,}")

        # 测试前向传播
        print("\n2. 测试前向传播...")
        batch_size = 4
        noise = torch.randn(batch_size, 100)

        generated = gan(noise)
        print(f"噪声形状: {noise.shape}")
        print(f"生成图像形状: {generated.shape}")

        # 测试判别器
        validity = gan.discriminate(generated)
        print(f"判别器输出形状: {validity.shape}")
        print(f"判别器输出范围: [{validity.min():.4f}, {validity.max():.4f}]")

        # 测试生成样本
        print("\n3. 测试生成样本...")
        samples = gan.generate(num_samples=3, device='cpu')
        print(f"生成样本形状: {samples.shape}")

        # 测试损失函数
        print("\n4. 测试损失函数...")
        loss_fn = create_gan_loss()

        real_validity = torch.rand(batch_size, 1) * 0.5 + 0.5  # 模拟真实样本判别
        fake_validity = torch.rand(batch_size, 1) * 0.5  # 模拟伪造样本判别

        d_loss = loss_fn.discriminator_loss(real_validity, fake_validity)
        g_loss = loss_fn.generator_loss(fake_validity)

        print(f"判别器损失: {d_loss.item():.4f}")
        print(f"生成器损失: {g_loss.item():.4f}")

        # 测试WGAN损失
        print("\n5. 测试WGAN损失...")
        wgan_loss_fn = create_gan_loss(use_wasserstein=True)

        # 注意：WGAN不使用Sigmoid，输出范围可能为任意实数
        real_validity_w = torch.randn(batch_size, 1)
        fake_validity_w = torch.randn(batch_size, 1)

        d_loss_w = wgan_loss_fn.discriminator_loss(real_validity_w, fake_validity_w)
        g_loss_w = wgan_loss_fn.generator_loss(fake_validity_w)

        print(f"WGAN判别器损失: {d_loss_w.item():.4f}")
        print(f"WGAN生成器损失: {g_loss_w.item():.4f}")

        print("\n✓ GAN模型测试通过")
        return True

    except Exception as e:
        print(f"\n✗ GAN模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_gan()
    if success:
        print("\nGAN模型测试完成!")
    else:
        print("\nGAN模型测试失败!")