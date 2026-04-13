"""
VAE训练器。
使用AdaNAG优化器训练VAE模型，支持前向KL和反向KL作为重建损失。
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import os
import time
import json
from tqdm import tqdm

from ..optimizers.adana_g import AdaNAG
from ..losses.kl_divergence import VAELoss


class VAETrainer:
    """VAE训练器"""

    def __init__(self, model, train_dataset, val_dataset=None, config=None):
        """
        初始化训练器

        参数:
            model: VAE模型
            train_dataset: 训练数据集
            val_dataset: 验证数据集，可选
            config: 训练配置字典
        """
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = self._validate_config(config)

        # 设备设置
        self.device = torch.device(self.config['device'])
        self.model.to(self.device)

        # 数据加载器
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=self.config['num_workers']
        )

        if val_dataset is not None:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=self.config['batch_size'],
                shuffle=False,
                num_workers=self.config['num_workers']
            )
        else:
            self.val_loader = None

        # 优化器
        self.optimizer = self._create_optimizer()

        # 损失函数
        self.criterion = VAELoss(
            recon_loss_type=self.config['recon_loss_type'],
            kl_mode=self.config['kl_mode'],
            kl_weight=self.config['kl_weight'],
            forward_kl_weight=self.config['forward_kl_weight'],
            reverse_kl_weight=self.config['reverse_kl_weight']
        )

        # 训练状态
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.recon_losses = []
        self.kl_losses = []

        # 创建输出目录
        os.makedirs(self.config['output_dir'], exist_ok=True)

    def _validate_config(self, config):
        """验证和设置默认配置"""
        default_config = {
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'batch_size': 64,
            'num_workers': 2,
            'learning_rate': 1e-3,
            'optimizer': 'adanag',  # 'adanag' 或 'adam'
            'betas': (0.9, 0.999),
            'eps': 1e-8,
            'weight_decay': 0,
            'epochs': 100,
            'recon_loss_type': 'mse',  # 'mse', 'bce', 'forward_kl', 'reverse_kl'
            'kl_mode': 'standard',  # 'standard', 'forward', 'reverse'
            'kl_weight': 1.0,
            'forward_kl_weight': 1.0,
            'reverse_kl_weight': 1.0,
            'save_interval': 10,
            'eval_interval': 5,
            'output_dir': './output/vae',
            'model_save_path': './output/vae/best_model.pth',
            'log_file': './output/vae/training_log.json'
        }

        if config is not None:
            default_config.update(config)

        return default_config

    def _create_optimizer(self):
        """创建优化器"""
        if self.config['optimizer'] == 'adanag':
            optimizer = AdaNAG(
                self.model.parameters(),
                lr=self.config['learning_rate'],
                betas=self.config['betas'],
                eps=self.config['eps'],
                weight_decay=self.config['weight_decay']
            )
        elif self.config['optimizer'] == 'adam':
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.config['learning_rate'],
                betas=self.config['betas'],
                eps=self.config['eps'],
                weight_decay=self.config['weight_decay']
            )
        else:
            raise ValueError(f"不支持的优化器: {self.config['optimizer']}")

        return optimizer

    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        epoch_loss = 0.0
        epoch_recon_loss = 0.0
        epoch_kl_loss = 0.0

        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch + 1}')
        for batch_idx, data in enumerate(pbar):
            # 移动数据到设备
            if isinstance(data, torch.Tensor):
                x = data.to(self.device)
            else:
                x = data[0].to(self.device)

            # 前向传播
            recon_mu, recon_logvar, mu, logvar = self.model(x)

            # 计算损失
            total_loss, recon_loss, kl_loss = self.criterion(
                x, recon_mu, recon_logvar, mu, logvar
            )

            # 反向传播
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

            # 记录损失
            epoch_loss += total_loss.item()
            epoch_recon_loss += recon_loss.item()
            epoch_kl_loss += kl_loss.item()

            # 更新进度条
            pbar.set_postfix({
                'loss': total_loss.item() / x.size(0),
                'recon': recon_loss.item() / x.size(0),
                'kl': kl_loss.item() / x.size(0)
            })

        # 计算平均损失
        num_batches = len(self.train_loader)
        avg_loss = epoch_loss / num_batches
        avg_recon_loss = epoch_recon_loss / num_batches
        avg_kl_loss = epoch_kl_loss / num_batches

        return avg_loss, avg_recon_loss, avg_kl_loss

    def validate(self):
        """验证模型"""
        if self.val_loader is None:
            return None, None, None

        self.model.eval()
        val_loss = 0.0
        val_recon_loss = 0.0
        val_kl_loss = 0.0

        with torch.no_grad():
            for data in self.val_loader:
                if isinstance(data, torch.Tensor):
                    x = data.to(self.device)
                else:
                    x = data[0].to(self.device)

                recon_mu, recon_logvar, mu, logvar = self.model(x)
                total_loss, recon_loss, kl_loss = self.criterion(
                    x, recon_mu, recon_logvar, mu, logvar
                )

                val_loss += total_loss.item()
                val_recon_loss += recon_loss.item()
                val_kl_loss += kl_loss.item()

        num_batches = len(self.val_loader)
        avg_loss = val_loss / num_batches
        avg_recon_loss = val_recon_loss / num_batches
        avg_kl_loss = val_kl_loss / num_batches

        return avg_loss, avg_recon_loss, avg_kl_loss

    def train(self):
        """完整训练过程"""
        print("开始训练VAE模型...")
        print(f"设备: {self.device}")
        print(f"优化器: {self.config['optimizer']}")
        print(f"重建损失类型: {self.config['recon_loss_type']}")
        print(f"KL模式: {self.config['kl_mode']}")
        print(f"批次大小: {self.config['batch_size']}")
        print(f"总epoch数: {self.config['epochs']}")
        print("-" * 50)

        start_time = time.time()

        for epoch in range(self.config['epochs']):
            self.current_epoch = epoch

            # 训练
            train_loss, train_recon, train_kl = self.train_epoch()

            # 记录训练损失
            self.train_losses.append(train_loss)
            self.recon_losses.append(train_recon)
            self.kl_losses.append(train_kl)

            # 验证
            if self.val_loader is not None and (epoch + 1) % self.config['eval_interval'] == 0:
                val_loss, val_recon, val_kl = self.validate()
                self.val_losses.append(val_loss)

                # 保存最佳模型
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_model(self.config['model_save_path'])
                    print(f"保存最佳模型，验证损失: {val_loss:.4f}")

                print(f"Epoch {epoch + 1:03d}/{self.config['epochs']:03d} | "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Val Loss: {val_loss:.4f} | "
                      f"Recon: {train_recon:.4f} | "
                      f"KL: {train_kl:.4f}")
            else:
                print(f"Epoch {epoch + 1:03d}/{self.config['epochs']:03d} | "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Recon: {train_recon:.4f} | "
                      f"KL: {train_kl:.4f}")

            # 保存检查点
            if (epoch + 1) % self.config['save_interval'] == 0:
                checkpoint_path = os.path.join(
                    self.config['output_dir'],
                    f'checkpoint_epoch_{epoch + 1}.pth'
                )
                self.save_checkpoint(checkpoint_path)

            # 保存训练日志
            self.save_training_log()

        training_time = time.time() - start_time
        print(f"\n训练完成! 总时间: {training_time:.2f}秒")
        print(f"最佳验证损失: {self.best_val_loss:.4f}")

        return self.train_losses, self.val_losses

    def save_model(self, path):
        """保存模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'epoch': self.current_epoch,
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }, path)
        print(f"模型已保存到: {path}")

    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.config = checkpoint['config']
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        print(f"模型已从 {path} 加载")

    def save_checkpoint(self, path):
        """保存检查点"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'recon_losses': self.recon_losses,
            'kl_losses': self.kl_losses,
            'best_val_loss': self.best_val_loss
        }
        torch.save(checkpoint, path)
        print(f"检查点已保存到: {path}")

    def save_training_log(self):
        """保存训练日志到JSON文件"""
        log_data = {
            'config': self.config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'recon_losses': self.recon_losses,
            'kl_losses': self.kl_losses,
            'best_val_loss': self.best_val_loss,
            'current_epoch': self.current_epoch
        }

        log_path = self.config['log_file']
        with open(log_path, 'w') as f:
            json.dump(log_data, f, indent=2)

    def generate_samples(self, n_samples=1000):
        """生成样本"""
        self.model.eval()
        with torch.no_grad():
            samples = self.model.sample(n_samples, self.device)
        return samples.cpu().numpy()


def test_trainer():
    """测试训练器"""
    print("测试VAE训练器...")

    # 导入必要的模块
    from ..datasets.gaussian_mixture import GaussianMixtureDataset
    from ..models.vae import VAE

    # 创建数据集
    train_dataset = GaussianMixtureDataset(n_samples=5000, seed=42)
    val_dataset = GaussianMixtureDataset(n_samples=1000, seed=43)

    # 创建模型
    model = VAE(input_dim=2, hidden_dim=64, latent_dim=5)

    # 训练配置
    config = {
        'device': 'cpu',  # 使用CPU进行测试
        'batch_size': 32,
        'epochs': 5,  # 测试用少量epoch
        'learning_rate': 1e-3,
        'optimizer': 'adanag',
        'recon_loss_type': 'mse',
        'kl_mode': 'standard',
        'output_dir': './test_output',
        'eval_interval': 2,
        'save_interval': 3
    }

    # 创建训练器
    trainer = VAETrainer(model, train_dataset, val_dataset, config)

    # 测试训练一个epoch
    print("\n测试单个epoch训练...")
    train_loss, train_recon, train_kl = trainer.train_epoch()
    print(f"训练损失: {train_loss:.4f}")
    print(f"重建损失: {train_recon:.4f}")
    print(f"KL损失: {train_kl:.4f}")

    # 测试验证
    print("\n测试验证...")
    val_loss, val_recon, val_kl = trainer.validate()
    print(f"验证损失: {val_loss:.4f}")
    print(f"验证重建损失: {val_recon:.4f}")
    print(f"验证KL损失: {val_kl:.4f}")

    # 测试生成样本
    print("\n测试生成样本...")
    samples = trainer.generate_samples(n_samples=10)
    print(f"生成样本形状: {samples.shape}")
    print(f"生成样本前5个:\n{samples[:5]}")

    # 测试保存和加载模型
    print("\n测试保存和加载模型...")
    test_model_path = './test_output/test_model.pth'
    trainer.save_model(test_model_path)

    # 创建新的训练器并加载模型
    new_model = VAE(input_dim=2, hidden_dim=64, latent_dim=5)
    new_trainer = VAETrainer(new_model, train_dataset, val_dataset, config)
    new_trainer.load_model(test_model_path)

    print(f"加载的epoch: {new_trainer.current_epoch}")
    print(f"加载的最佳验证损失: {new_trainer.best_val_loss:.4f}")

    # 清理测试文件
    import shutil
    if os.path.exists('./test_output'):
        shutil.rmtree('./test_output')
        print("清理测试输出目录")

    return trainer


if __name__ == "__main__":
    trainer = test_trainer()
    print("\n测试完成!")