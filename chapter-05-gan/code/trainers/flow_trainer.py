"""
流模型训练器。
支持RealNVP、Glow等流模型的训练，使用最大似然估计。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import time
import os
from tqdm import tqdm


class FlowTrainer:
    """流模型训练器"""

    def __init__(self, model, device='cuda', lr=1e-3, weight_decay=1e-5,
                 grad_clip=1.0, log_dir='./logs'):
        """
        参数:
            model: 流模型
            device: 训练设备
            lr: 学习率
            weight_decay: 权重衰减
            grad_clip: 梯度裁剪
            log_dir: 日志目录
        """
        self.model = model.to(device)
        self.device = device
        self.lr = lr
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.log_dir = log_dir

        # 创建优化器
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_nll': [],
            'val_nll': [],
            'lr': []
        }

        # 创建日志目录
        os.makedirs(log_dir, exist_ok=True)

    def train_epoch(self, dataloader, epoch, verbose=True):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_nll = 0.0
        num_batches = len(dataloader)

        pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}') if verbose else dataloader

        for batch_idx, data in enumerate(pbar):
            # 处理不同格式的数据
            if isinstance(data, (list, tuple)):
                x = data[0]
            else:
                x = data

            # 移动到设备
            x = x.to(self.device)

            # 前向传播计算负对数似然
            # 流模型的前向传播返回(z, log_prob, log_det)
            z, log_prob, log_det = self.model(x)
            nll = -log_prob.mean()  # 负对数似然

            # 反向传播
            self.optimizer.zero_grad()
            nll.backward()

            # 梯度裁剪
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.grad_clip
                )

            # 优化
            self.optimizer.step()

            # 记录损失
            total_loss += nll.item()
            total_nll += nll.item()

            # 更新进度条
            if verbose:
                pbar.set_postfix({
                    'nll': nll.item(),
                    'avg_nll': total_loss / (batch_idx + 1)
                })

        avg_loss = total_loss / num_batches
        avg_nll = total_nll / num_batches

        return avg_loss, avg_nll

    def validate(self, dataloader):
        """验证"""
        self.model.eval()
        total_loss = 0.0
        total_nll = 0.0
        num_batches = len(dataloader)

        with torch.no_grad():
            for data in dataloader:
                if isinstance(data, (list, tuple)):
                    x = data[0]
                else:
                    x = data

                x = x.to(self.device)

                # 前向传播
                z, log_prob, log_det = self.model(x)
                nll = -log_prob.mean()

                total_loss += nll.item()
                total_nll += nll.item()

        avg_loss = total_loss / num_batches
        avg_nll = total_nll / num_batches

        return avg_loss, avg_nll

    def train(self, train_loader, val_loader, num_epochs=100,
              save_freq=10, verbose=True):
        """完整训练过程"""
        best_val_loss = float('inf')
        best_model_state = None

        print("开始训练流模型...")
        print(f"设备: {self.device}")
        print(f"参数数量: {sum(p.numel() for p in self.model.parameters()):,}")

        for epoch in range(num_epochs):
            # 训练
            train_loss, train_nll = self.train_epoch(
                train_loader, epoch, verbose
            )

            # 验证
            val_loss, val_nll = self.validate(val_loader)

            # 学习率调度
            self.scheduler.step(val_loss)

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_nll'].append(train_nll)
            self.history['val_nll'].append(val_nll)
            self.history['lr'].append(self.optimizer.param_groups[0]['lr'])

            # 打印进度
            if verbose:
                print(f'Epoch {epoch+1:03d}/{num_epochs}: '
                      f'train_nll={train_nll:.4f}, '
                      f'val_nll={val_nll:.4f}, '
                      f'lr={self.history["lr"][-1]:.6f}')

            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = self.model.state_dict().copy()
                self.save_checkpoint('best_model.pth')

            # 定期保存检查点
            if (epoch + 1) % save_freq == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth')

        # 恢复最佳模型
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        return self.history

    def evaluate(self, dataloader, compute_bpd=True):
        """
        评估模型

        参数:
            dataloader: 数据加载器
            compute_bpd: 是否计算比特位数（Bits per Dimension）

        返回:
            metrics: 评估指标字典
        """
        self.model.eval()
        total_nll = 0.0
        total_bpd = 0.0
        num_samples = 0

        with torch.no_grad():
            for data in dataloader:
                if isinstance(data, (list, tuple)):
                    x = data[0]
                else:
                    x = data

                x = x.to(self.device)
                batch_size = x.size(0)

                # 前向传播
                z, log_prob, log_det = self.model(x)
                nll = -log_prob.mean()

                total_nll += nll.item() * batch_size

                # 计算比特位数（Bits per Dimension）
                if compute_bpd:
                    # 假设数据范围是[0,1]（经过logit变换后不是，但作为相对指标）
                    # BPD = NLL / (dim * log(2))
                    dim = np.prod(x.shape[1:])
                    bpd = nll.item() / (dim * np.log(2))
                    total_bpd += bpd * batch_size

                num_samples += batch_size

        avg_nll = total_nll / num_samples
        avg_bpd = total_bpd / num_samples if compute_bpd else None

        metrics = {
            'nll': avg_nll,
            'bpd': avg_bpd,
            'num_samples': num_samples
        }

        return metrics

    def generate_samples(self, num_samples, temperature=1.0):
        """生成样本"""
        self.model.eval()
        with torch.no_grad():
            # 从基础分布采样
            if hasattr(self.model, 'sample'):
                samples = self.model.sample(num_samples, device=self.device)
            else:
                # 手动采样
                z = torch.randn(num_samples, self.model.base_dist.dim, device=self.device)
                z = z * temperature  # 温度调节
                samples = self.model.inverse(z)

        return samples

    def interpolate(self, x1, x2, num_steps=10):
        """在隐空间插值"""
        self.model.eval()
        with torch.no_grad():
            # 前向变换到隐空间
            z1, _, _ = self.model(x1.unsqueeze(0).to(self.device))
            z2, _, _ = self.model(x2.unsqueeze(0).to(self.device))

            # 线性插值
            alphas = torch.linspace(0, 1, num_steps, device=self.device)
            interpolations = []
            for alpha in alphas:
                z = (1 - alpha) * z1 + alpha * z2
                x = self.model.inverse(z)
                interpolations.append(x.squeeze(0))

            interpolations = torch.stack(interpolations)

        return interpolations

    def save_checkpoint(self, filename):
        """保存检查点"""
        checkpoint_path = os.path.join(self.log_dir, filename)
        checkpoint = {
            'epoch': len(self.history['train_loss']),
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'best_val_loss': min(self.history['val_loss']) if self.history['val_loss'] else float('inf')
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
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']

        print(f"加载检查点: {checkpoint_path}")
        print(f"已训练epoch数: {checkpoint['epoch']}")
        print(f"最佳验证损失: {checkpoint['best_val_loss']:.4f}")

        return True


def create_flow_trainer(model, **kwargs):
    """创建流模型训练器"""
    return FlowTrainer(model, **kwargs)


def test_flow_trainer():
    """测试流模型训练器"""
    print("=" * 60)
    print("测试流模型训练器")
    print("=" * 60)

    try:
        # 导入模型
        from models.flow_models import create_realnvp
        from datasets.toy_datasets import create_toy_dataloader

        # 创建简单模型
        print("1. 创建模型和训练器...")
        model = create_realnvp(
            input_shape=(2,),
            hidden_dim=32,
            num_scales=1,
            num_blocks_per_scale=1
        )

        trainer = FlowTrainer(
            model,
            device='cpu',
            lr=1e-3,
            log_dir='./test_logs'
        )

        print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

        # 创建玩具数据集
        print("\n2. 创建数据集...")
        dataset, dataloader = create_toy_dataloader(
            distribution='gaussian_mixture',
            batch_size=32,
            n_samples=100
        )

        # 测试单个epoch训练
        print("\n3. 测试单个epoch训练...")
        train_loss, train_nll = trainer.train_epoch(dataloader, epoch=0, verbose=False)
        print(f"训练损失: {train_loss:.4f}")
        print(f"训练NLL: {train_nll:.4f}")

        # 测试验证
        print("\n4. 测试验证...")
        val_loss, val_nll = trainer.validate(dataloader)
        print(f"验证损失: {val_loss:.4f}")
        print(f"验证NLL: {val_nll:.4f}")

        # 测试评估
        print("\n5. 测试评估...")
        metrics = trainer.evaluate(dataloader, compute_bpd=True)
        print(f"评估NLL: {metrics['nll']:.4f}")
        if metrics['bpd'] is not None:
            print(f"比特位数: {metrics['bpd']:.4f}")

        # 测试生成样本
        print("\n6. 测试生成样本...")
        samples = trainer.generate_samples(num_samples=5)
        print(f"生成样本形状: {samples.shape}")

        # 测试插值
        print("\n7. 测试隐空间插值...")
        x1 = dataset[0].unsqueeze(0)
        x2 = dataset[1].unsqueeze(0)
        interpolations = trainer.interpolate(x1, x2, num_steps=5)
        print(f"插值形状: {interpolations.shape}")

        # 测试检查点保存/加载
        print("\n8. 测试检查点...")
        checkpoint_path = trainer.save_checkpoint('test_checkpoint.pth')
        print(f"保存检查点: {checkpoint_path}")

        loaded = trainer.load_checkpoint('test_checkpoint.pth')
        print(f"加载检查点成功: {loaded}")

        # 清理测试文件
        import shutil
        if os.path.exists('./test_logs'):
            shutil.rmtree('./test_logs')

        print("\n✓ 流模型训练器测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 流模型训练器测试失败: {e}")
        import traceback
        traceback.print_exc()

        # 清理测试文件
        if os.path.exists('./test_logs'):
            import shutil
            shutil.rmtree('./test_logs')

        return False


if __name__ == "__main__":
    # 运行测试
    success = test_flow_trainer()
    if success:
        print("\n流模型训练器测试完成!")
    else:
        print("\n流模型训练器测试失败!")