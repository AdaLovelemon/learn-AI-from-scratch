"""
GAN训练器（作为流模型的对比）。
支持标准GAN、DCGAN等模型的对抗训练。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import time
import os
from tqdm import tqdm


class GANTrainer:
    """GAN训练器"""

    def __init__(self, generator, discriminator, device='cuda',
                 g_lr=1e-4, d_lr=4e-4, beta1=0.5, beta2=0.999,
                 log_dir='./gan_logs'):
        """
        参数:
            generator: 生成器
            discriminator: 判别器
            device: 训练设备
            g_lr: 生成器学习率
            d_lr: 判别器学习率
            beta1: Adam beta1参数
            beta2: Adam beta2参数
            log_dir: 日志目录
        """
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
        self.device = device

        # 创建优化器
        self.g_optimizer = optim.Adam(
            generator.parameters(),
            lr=g_lr,
            betas=(beta1, beta2)
        )
        self.d_optimizer = optim.Adam(
            discriminator.parameters(),
            lr=d_lr,
            betas=(beta1, beta2)
        )

        # 损失函数（二元交叉熵）
        self.criterion = nn.BCELoss()

        # 训练历史
        self.history = {
            'g_loss': [],
            'd_loss': [],
            'd_real': [],  # 真实样本的判别器输出均值
            'd_fake': [],  # 生成样本的判别器输出均值
            'g_lr': [],
            'd_lr': []
        }

        # 创建日志目录
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir

    def train_epoch(self, dataloader, epoch, verbose=True):
        """训练一个epoch"""
        self.generator.train()
        self.discriminator.train()

        g_loss_total = 0.0
        d_loss_total = 0.0
        d_real_total = 0.0
        d_fake_total = 0.0
        num_batches = len(dataloader)

        pbar = tqdm(dataloader, desc=f'GAN Epoch {epoch+1}') if verbose else dataloader

        for batch_idx, (real_imgs, _) in enumerate(pbar):
            batch_size = real_imgs.size(0)
            real_imgs = real_imgs.to(self.device)

            # 创建标签
            real_labels = torch.ones(batch_size, 1, device=self.device)
            fake_labels = torch.zeros(batch_size, 1, device=self.device)

            # ====================
            #  训练判别器
            # ====================
            self.d_optimizer.zero_grad()

            # 真实样本的损失
            real_validity = self.discriminator(real_imgs)
            d_real_loss = self.criterion(real_validity, real_labels)

            # 生成样本的损失
            z = torch.randn(batch_size, self.generator.noise_dim, device=self.device)
            fake_imgs = self.generator(z)
            fake_validity = self.discriminator(fake_imgs.detach())
            d_fake_loss = self.criterion(fake_validity, fake_labels)

            # 总判别器损失
            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            self.d_optimizer.step()

            # ====================
            #  训练生成器
            # ====================
            self.g_optimizer.zero_grad()

            # 生成器希望判别器将生成样本判断为真实
            z = torch.randn(batch_size, self.generator.noise_dim, device=self.device)
            fake_imgs = self.generator(z)
            fake_validity = self.discriminator(fake_imgs)
            g_loss = self.criterion(fake_validity, real_labels)

            g_loss.backward()
            self.g_optimizer.step()

            # 记录统计信息
            g_loss_total += g_loss.item()
            d_loss_total += d_loss.item()
            d_real_total += real_validity.mean().item()
            d_fake_total += fake_validity.mean().item()

            # 更新进度条
            if verbose:
                pbar.set_postfix({
                    'g_loss': g_loss.item(),
                    'd_loss': d_loss.item(),
                    'D(x)': real_validity.mean().item(),
                    'D(G(z))': fake_validity.mean().item()
                })

        avg_g_loss = g_loss_total / num_batches
        avg_d_loss = d_loss_total / num_batches
        avg_d_real = d_real_total / num_batches
        avg_d_fake = d_fake_total / num_batches

        return avg_g_loss, avg_d_loss, avg_d_real, avg_d_fake

    def validate(self, dataloader):
        """验证（计算FID等指标，这里简化）"""
        self.generator.eval()
        self.discriminator.eval()

        g_loss_total = 0.0
        d_loss_total = 0.0
        num_batches = len(dataloader)

        with torch.no_grad():
            for real_imgs, _ in dataloader:
                batch_size = real_imgs.size(0)
                real_imgs = real_imgs.to(self.device)

                # 创建标签
                real_labels = torch.ones(batch_size, 1, device=self.device)
                fake_labels = torch.zeros(batch_size, 1, device=self.device)

                # 判别器在真实样本上的输出
                real_validity = self.discriminator(real_imgs)
                d_real_loss = self.criterion(real_validity, real_labels)

                # 生成样本
                z = torch.randn(batch_size, self.generator.noise_dim, device=self.device)
                fake_imgs = self.generator(z)
                fake_validity = self.discriminator(fake_imgs)
                d_fake_loss = self.criterion(fake_validity, fake_labels)

                d_loss = d_real_loss + d_fake_loss

                # 生成器损失
                g_loss = self.criterion(fake_validity, real_labels)

                g_loss_total += g_loss.item()
                d_loss_total += d_loss.item()

        avg_g_loss = g_loss_total / num_batches
        avg_d_loss = d_loss_total / num_batches

        return avg_g_loss, avg_d_loss

    def train(self, train_loader, val_loader, num_epochs=100,
              save_freq=10, verbose=True):
        """完整训练过程"""
        print("开始训练GAN...")
        print(f"设备: {self.device}")
        print(f"生成器参数量: {sum(p.numel() for p in self.generator.parameters()):,}")
        print(f"判别器参数量: {sum(p.numel() for p in self.discriminator.parameters()):,}")

        best_g_loss = float('inf')
        best_model_state = None

        for epoch in range(num_epochs):
            # 训练
            g_loss, d_loss, d_real, d_fake = self.train_epoch(
                train_loader, epoch, verbose
            )

            # 验证
            val_g_loss, val_d_loss = self.validate(val_loader)

            # 记录历史
            self.history['g_loss'].append(g_loss)
            self.history['d_loss'].append(d_loss)
            self.history['d_real'].append(d_real)
            self.history['d_fake'].append(d_fake)
            self.history['g_lr'].append(self.g_optimizer.param_groups[0]['lr'])
            self.history['d_lr'].append(self.d_optimizer.param_groups[0]['lr'])

            # 打印进度
            if verbose:
                print(f'Epoch {epoch+1:03d}/{num_epochs}: '
                      f'g_loss={g_loss:.4f}, '
                      f'd_loss={d_loss:.4f}, '
                      f'D(x)={d_real:.4f}, '
                      f'D(G(z))={d_fake:.4f}, '
                      f'val_g={val_g_loss:.4f}')

            # 保存最佳模型
            if g_loss < best_g_loss:
                best_g_loss = g_loss
                best_model_state = {
                    'generator': self.generator.state_dict().copy(),
                    'discriminator': self.discriminator.state_dict().copy()
                }
                self.save_checkpoint('best_gan.pth')

            # 定期保存检查点
            if (epoch + 1) % save_freq == 0:
                self.save_checkpoint(f'gan_checkpoint_epoch_{epoch+1}.pth')

        # 恢复最佳模型
        if best_model_state is not None:
            self.generator.load_state_dict(best_model_state['generator'])
            self.discriminator.load_state_dict(best_model_state['discriminator'])

        return self.history

    def generate_samples(self, num_samples, noise=None):
        """生成样本"""
        self.generator.eval()
        with torch.no_grad():
            if noise is None:
                noise = torch.randn(num_samples, self.generator.noise_dim, device=self.device)
            samples = self.generator(noise)
        return samples

    def interpolate(self, z1, z2, num_steps=10):
        """在噪声空间插值"""
        self.generator.eval()
        with torch.no_grad():
            alphas = torch.linspace(0, 1, num_steps, device=self.device)
            interpolations = []
            for alpha in alphas:
                z = (1 - alpha) * z1 + alpha * z2
                img = self.generator(z)
                interpolations.append(img.squeeze(0))

            interpolations = torch.stack(interpolations)

        return interpolations

    def evaluate_fid(self, dataloader, num_samples=10000):
        """
        计算FID分数（简化版，实际需要特征提取）

        注意：完整FID计算需要预训练的Inception模型
        这里提供一个简化实现框架
        """
        self.generator.eval()

        # 收集真实样本特征
        real_features = []
        for real_imgs, _ in dataloader:
            real_imgs = real_imgs.to(self.device)
            # 这里应该使用Inception网络提取特征
            # 简化：直接展平
            features = real_imgs.view(real_imgs.size(0), -1)
            real_features.append(features.cpu().numpy())

        real_features = np.concatenate(real_features, axis=0)
        real_features = real_features[:num_samples]

        # 生成样本特征
        fake_features = []
        num_batches = (num_samples + 63) // 64
        for i in range(num_batches):
            batch_size = min(64, num_samples - i * 64)
            z = torch.randn(batch_size, self.generator.noise_dim, device=self.device)
            fake_imgs = self.generator(z)
            features = fake_imgs.view(fake_imgs.size(0), -1)
            fake_features.append(features.cpu().numpy())

        fake_features = np.concatenate(fake_features, axis=0)

        # 计算FID（简化）
        mu_real = np.mean(real_features, axis=0)
        sigma_real = np.cov(real_features, rowvar=False)

        mu_fake = np.mean(fake_features, axis=0)
        sigma_fake = np.cov(fake_features, rowvar=False)

        # FID = ||μ_real - μ_fake||^2 + Tr(Σ_real + Σ_fake - 2(Σ_real·Σ_fake)^(1/2))
        # 简化：只计算均值差异
        fid = np.sum((mu_real - mu_fake) ** 2)

        return fid

    def save_checkpoint(self, filename):
        """保存检查点"""
        checkpoint_path = os.path.join(self.log_dir, filename)
        checkpoint = {
            'epoch': len(self.history['g_loss']),
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'g_optimizer_state_dict': self.g_optimizer.state_dict(),
            'd_optimizer_state_dict': self.d_optimizer.state_dict(),
            'history': self.history
        }
        torch.save(checkpoint, checkpoint_path)
        return checkpoint_path

    def load_checkpoint(self, filename):
        """加载检查点"""
        checkpoint_path = os.path.join(self.log_dir, filename)
        if not os.path.exists(checkpoint_path):
            print(f"检查点不存在: {checkpoint_path}")
            return False

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
        self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
        self.history = checkpoint['history']

        print(f"加载检查点: {checkpoint_path}")
        print(f"已训练epoch数: {checkpoint['epoch']}")

        return True


class WGAN_GPTrainer(GANTrainer):
    """WGAN-GP训练器（带梯度惩罚）"""

    def __init__(self, generator, discriminator, device='cuda',
                 g_lr=1e-4, d_lr=4e-4, beta1=0.5, beta2=0.9,
                 lambda_gp=10, n_critic=5, log_dir='./wgan_logs'):
        """
        参数:
            lambda_gp: 梯度惩罚系数
            n_critic: 判别器更新次数 / 生成器更新次数
        """
        super().__init__(generator, discriminator, device, g_lr, d_lr,
                         beta1, beta2, log_dir)

        self.lambda_gp = lambda_gp
        self.n_critic = n_critic

        # WGAN使用Wasserstein距离，不需要BCELoss
        self.criterion = None

    def compute_gradient_penalty(self, real_imgs, fake_imgs):
        """计算梯度惩罚"""
        batch_size = real_imgs.size(0)
        alpha = torch.rand(batch_size, 1, 1, 1, device=self.device)
        alpha = alpha.expand_as(real_imgs)

        # 插值样本
        interpolated = alpha * real_imgs + (1 - alpha) * fake_imgs
        interpolated.requires_grad_(True)

        # 判别器在插值样本上的输出
        validity = self.discriminator(interpolated)

        # 计算梯度
        grad_outputs = torch.ones(validity.size(), device=self.device,
                                  requires_grad=False)
        gradients = torch.autograd.grad(
            outputs=validity,
            inputs=interpolated,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]

        gradients = gradients.view(batch_size, -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()

        return gradient_penalty

    def train_epoch(self, dataloader, epoch, verbose=True):
        """训练一个epoch（WGAN-GP版本）"""
        self.generator.train()
        self.discriminator.train()

        g_loss_total = 0.0
        d_loss_total = 0.0
        d_real_total = 0.0
        d_fake_total = 0.0
        num_batches = len(dataloader)

        pbar = tqdm(dataloader, desc=f'WGAN Epoch {epoch+1}') if verbose else dataloader

        for batch_idx, (real_imgs, _) in enumerate(pbar):
            batch_size = real_imgs.size(0)
            real_imgs = real_imgs.to(self.device)

            # ====================
            #  训练判别器（n_critic次）
            # ====================
            d_loss_batch = 0.0
            for _ in range(self.n_critic):
                self.d_optimizer.zero_grad()

                # 真实样本
                real_validity = self.discriminator(real_imgs)

                # 生成样本
                z = torch.randn(batch_size, self.generator.noise_dim, device=self.device)
                fake_imgs = self.generator(z).detach()
                fake_validity = self.discriminator(fake_imgs)

                # 梯度惩罚
                gradient_penalty = self.compute_gradient_penalty(real_imgs, fake_imgs)

                # Wasserstein距离 + 梯度惩罚
                d_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + self.lambda_gp * gradient_penalty

                d_loss.backward()
                self.d_optimizer.step()

                d_loss_batch += d_loss.item()

            # ====================
            #  训练生成器
            # ====================
            self.g_optimizer.zero_grad()

            z = torch.randn(batch_size, self.generator.noise_dim, device=self.device)
            fake_imgs = self.generator(z)
            fake_validity = self.discriminator(fake_imgs)

            # 生成器希望最大化判别器对生成样本的输出
            g_loss = -torch.mean(fake_validity)

            g_loss.backward()
            self.g_optimizer.step()

            # 记录统计信息
            g_loss_total += g_loss.item()
            d_loss_total += d_loss_batch / self.n_critic
            d_real_total += real_validity.mean().item()
            d_fake_total += fake_validity.mean().item()

            # 更新进度条
            if verbose:
                pbar.set_postfix({
                    'g_loss': g_loss.item(),
                    'd_loss': d_loss_batch / self.n_critic,
                    'D(x)': real_validity.mean().item(),
                    'D(G(z))': fake_validity.mean().item()
                })

        avg_g_loss = g_loss_total / num_batches
        avg_d_loss = d_loss_total / num_batches
        avg_d_real = d_real_total / num_batches
        avg_d_fake = d_fake_total / num_batches

        return avg_g_loss, avg_d_loss, avg_d_real, avg_d_fake


def create_gan_trainer(generator, discriminator, gan_type='standard', **kwargs):
    """创建GAN训练器"""
    if gan_type == 'standard':
        return GANTrainer(generator, discriminator, **kwargs)
    elif gan_type == 'wgan_gp':
        return WGAN_GPTrainer(generator, discriminator, **kwargs)
    else:
        raise ValueError(f"未知GAN类型: {gan_type}")


def test_gan_trainer():
    """测试GAN训练器"""
    print("=" * 60)
    print("测试GAN训练器")
    print("=" * 60)

    try:
        # 导入模型
        from models.dcgan import create_dcgan
        from datasets.image_dataset import create_image_dataloader

        # 创建模型
        print("1. 创建模型和训练器...")
        dcgan = create_dcgan(
            noise_dim=100,
            ngf=32,
            ndf=32,
            nc=1,
            img_size=28
        )

        trainer = GANTrainer(
            dcgan.generator,
            dcgan.discriminator,
            device='cpu',
            log_dir='./test_gan_logs'
        )

        print(f"生成器参数量: {sum(p.numel() for p in dcgan.generator.parameters()):,}")
        print(f"判别器参数量: {sum(p.numel() for p in dcgan.discriminator.parameters()):,}")

        # 创建测试数据集
        print("\n2. 创建数据集...")
        dataset, dataloader = create_image_dataloader(
            dataset_name='mnist',
            batch_size=16,
            train=True,
            download=True
        )

        # 测试单个epoch训练
        print("\n3. 测试单个epoch训练...")
        g_loss, d_loss, d_real, d_fake = trainer.train_epoch(
            dataloader, epoch=0, verbose=False
        )
        print(f"生成器损失: {g_loss:.4f}")
        print(f"判别器损失: {d_loss:.4f}")
        print(f"D(x): {d_real:.4f}")
        print(f"D(G(z)): {d_fake:.4f}")

        # 测试生成样本
        print("\n4. 测试生成样本...")
        samples = trainer.generate_samples(num_samples=5)
        print(f"生成样本形状: {samples.shape}")

        # 测试插值
        print("\n5. 测试噪声空间插值...")
        z1 = torch.randn(1, 100)
        z2 = torch.randn(1, 100)
        interpolations = trainer.interpolate(z1, z2, num_steps=5)
        print(f"插值形状: {interpolations.shape}")

        # 测试检查点
        print("\n6. 测试检查点...")
        checkpoint_path = trainer.save_checkpoint('test_gan_checkpoint.pth')
        print(f"保存检查点: {checkpoint_path}")

        loaded = trainer.load_checkpoint('test_gan_checkpoint.pth')
        print(f"加载检查点成功: {loaded}")

        # 清理测试文件
        import shutil
        if os.path.exists('./test_gan_logs'):
            shutil.rmtree('./test_gan_logs')
        if os.path.exists('./test_logs'):
            shutil.rmtree('./test_logs')

        print("\n✓ GAN训练器测试通过")
        return True

    except Exception as e:
        print(f"\n✗ GAN训练器测试失败: {e}")
        import traceback
        traceback.print_exc()

        # 清理测试文件
        if os.path.exists('./test_gan_logs'):
            import shutil
            shutil.rmtree('./test_gan_logs')

        return False


if __name__ == "__main__":
    # 运行测试
    success = test_gan_trainer()
    if success:
        print("\nGAN训练器测试完成!")
    else:
        print("\nGAN训练器测试失败!")