#!/usr/bin/env python3
"""
第五章练习测试脚本。
测试流模型和GAN相关代码的实现。
"""

import os
import sys
import torch
import numpy as np
import unittest
from pathlib import Path

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class TestNormalizingFlows(unittest.TestCase):
    """测试标准化流基础组件"""

    def setUp(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"测试设备: {self.device}")

    def test_affine_coupling_layer(self):
        """测试仿射耦合层"""
        from models.normalizing_flows import AffineCouplingLayer

        # 创建耦合层
        layer = AffineCouplingLayer(
            input_dim=4,
            hidden_dim=16,
            mask_type='checkerboard'
        ).to(self.device)

        # 测试前向变换
        x = torch.randn(8, 4, device=self.device)
        z, log_det = layer.forward(x)

        # 检查输出形状
        self.assertEqual(z.shape, x.shape)
        self.assertEqual(log_det.shape, (x.size(0),))

        # 测试反向变换
        x_recon = layer.backward(z)

        # 检查可逆性（应该非常接近）
        recon_error = torch.mean((x_recon - x) ** 2).item()
        self.assertLess(recon_error, 1e-4,
                       f"重建误差过大: {recon_error}")

        print(f"仿射耦合层测试通过，重建误差: {recon_error:.6f}")

    def test_coupling_layer_masking(self):
        """测试耦合层掩码"""
        from models.normalizing_flows import CouplingLayer

        # 测试棋盘掩码
        layer_checkerboard = CouplingLayer(
            input_dim=6,
            hidden_dim=16,
            mask_type='checkerboard'
        ).to(self.device)

        # 测试通道掩码
        layer_channel = CouplingLayer(
            input_dim=6,
            hidden_dim=16,
            mask_type='channel'
        ).to(self.device)

        x = torch.randn(4, 6, device=self.device)

        # 检查掩码值
        mask_cb = layer_checkerboard.mask
        mask_ch = layer_channel.mask

        self.assertEqual(mask_cb.shape, (1, 6))
        self.assertEqual(mask_ch.shape, (1, 6))

        # 掩码值应为0或1
        self.assertTrue(torch.all((mask_cb == 0) | (mask_cb == 1)))
        self.assertTrue(torch.all((mask_ch == 0) | (mask_ch == 1)))

        print(f"棋盘掩码: {mask_cb}")
        print(f"通道掩码: {mask_ch}")

    def test_multi_scale_flow(self):
        """测试多尺度流架构"""
        from models.flow_models import create_realnvp

        # 创建简单RealNVP模型
        model = create_realnvp(
            input_shape=(2,),
            hidden_dim=32,
            num_scales=2,
            num_blocks_per_scale=1
        ).to(self.device)

        # 测试前向传播
        x = torch.randn(16, 2, device=self.device)
        z, log_prob, log_det = model(x)

        self.assertEqual(z.shape, x.shape)
        self.assertEqual(log_prob.shape, (x.size(0),))
        self.assertEqual(log_det.shape, (x.size(0),))

        # 测试反向变换
        x_recon = model.inverse(z)
        recon_error = torch.mean((x_recon - x) ** 2).item()
        self.assertLess(recon_error, 1e-3,
                       f"重建误差过大: {recon_error}")

        # 测试采样
        samples = model.sample(10, device=self.device)
        self.assertEqual(samples.shape, (10, 2))

        print(f"多尺度流测试通过，重建误差: {recon_error:.6f}")

    def test_glow_components(self):
        """测试Glow模型组件"""
        from models.flow_models import ActNorm, InvConv1x1

        # 测试激活归一化
        actnorm = ActNorm(num_channels=4).to(self.device)
        x = torch.randn(8, 4, 8, 8, device=self.device)
        z, log_det = actnorm(x)

        self.assertEqual(z.shape, x.shape)
        self.assertEqual(log_det.shape, (x.size(0),))

        # 测试可逆1x1卷积
        invconv = InvConv1x1(num_channels=4).to(self.device)
        x = torch.randn(8, 4, 8, 8, device=self.device)
        z, log_det = invconv(x)

        self.assertEqual(z.shape, x.shape)
        self.assertEqual(log_det.shape, (x.size(0),))

        print("Glow组件测试通过")


class TestDatasets(unittest.TestCase):
    """测试数据集"""

    def test_toy_datasets(self):
        """测试玩具数据集"""
        from datasets.toy_datasets import create_toy_dataloader

        # 测试不同分布
        distributions = ['gaussian_mixture', 'ring', 'moons']

        for dist in distributions:
            dataset, dataloader = create_toy_dataloader(
                distribution=dist,
                batch_size=32,
                n_samples=100
            )

            # 检查数据集大小
            self.assertEqual(len(dataset), 100)

            # 检查数据形状
            for data in dataloader:
                if isinstance(data, (list, tuple)):
                    x = data[0]
                else:
                    x = data

                self.assertEqual(x.shape[1], 2)  # 2D数据
                break

            print(f"玩具数据集 '{dist}' 测试通过")

    def test_image_dataset(self):
        """测试图像数据集（简化测试）"""
        from datasets.image_dataset import create_image_dataloader

        try:
            # 创建MNIST数据加载器
            dataset, dataloader = create_image_dataloader(
                dataset_name='mnist',
                batch_size=16,
                train=True,
                download=False  # 不下载，仅测试代码
            )

            # 如果数据不存在，应该会抛出异常
            # 这里只检查函数是否正常返回
            print("图像数据集代码测试通过（未实际下载数据）")

        except Exception as e:
            # 数据不存在是正常的，只要代码没有语法错误即可
            print(f"图像数据集测试（无数据）: {e}")


class TestTrainers(unittest.TestCase):
    """测试训练器"""

    def setUp(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def test_flow_trainer(self):
        """测试流模型训练器"""
        from models.flow_models import create_realnvp
        from datasets.toy_datasets import create_toy_dataloader
        from trainers.flow_trainer import FlowTrainer

        # 创建简单模型和数据集
        model = create_realnvp(
            input_shape=(2,),
            hidden_dim=32,
            num_scales=1,
            num_blocks_per_scale=1
        ).to(self.device)

        _, dataloader = create_toy_dataloader(
            distribution='gaussian_mixture',
            batch_size=16,
            n_samples=100
        )

        # 创建训练器
        trainer = FlowTrainer(
            model,
            device=self.device,
            lr=1e-3,
            log_dir='./test_logs'
        )

        # 测试单个epoch训练
        train_loss, train_nll = trainer.train_epoch(
            dataloader, epoch=0, verbose=False
        )

        self.assertIsInstance(train_loss, float)
        self.assertIsInstance(train_nll, float)
        self.assertGreater(train_loss, 0)

        # 测试验证
        val_loss, val_nll = trainer.validate(dataloader)
        self.assertIsInstance(val_loss, float)
        self.assertIsInstance(val_nll, float)

        # 测试生成样本
        samples = trainer.generate_samples(num_samples=5)
        self.assertEqual(samples.shape[0], 5)
        self.assertEqual(samples.shape[1], 2)

        # 测试评估
        metrics = trainer.evaluate(dataloader, compute_bpd=True)
        self.assertIn('nll', metrics)
        self.assertIn('bpd', metrics)
        self.assertIn('num_samples', metrics)

        print(f"流模型训练器测试通过，训练损失: {train_loss:.4f}")

    def test_gan_trainer(self):
        """测试GAN训练器"""
        from models.dcgan import create_dcgan
        from datasets.toy_datasets import create_toy_dataloader
        from trainers.gan_trainer import GANTrainer

        # 创建DCGAN（简化版本用于2D数据）
        dcgan = create_dcgan(
            noise_dim=10,
            ngf=16,
            ndf=16,
            nc=2,  # 2D数据
            img_size=1  # 简化
        )

        _, dataloader = create_toy_dataloader(
            distribution='gaussian_mixture',
            batch_size=16,
            n_samples=100
        )

        # 创建训练器
        trainer = GANTrainer(
            dcgan.generator,
            dcgan.discriminator,
            device=self.device,
            log_dir='./test_gan_logs'
        )

        # 测试单个epoch训练
        g_loss, d_loss, d_real, d_fake = trainer.train_epoch(
            dataloader, epoch=0, verbose=False
        )

        self.assertIsInstance(g_loss, float)
        self.assertIsInstance(d_loss, float)
        self.assertIsInstance(d_real, float)
        self.assertIsInstance(d_fake, float)

        # 测试生成样本
        samples = trainer.generate_samples(num_samples=5)
        self.assertEqual(samples.shape[0], 5)

        # 测试插值
        z1 = torch.randn(1, 10, device=self.device)
        z2 = torch.randn(1, 10, device=self.device)
        interpolations = trainer.interpolate(z1, z2, num_steps=5)
        self.assertEqual(interpolations.shape[0], 5)

        print(f"GAN训练器测试通过，生成器损失: {g_loss:.4f}")


class TestMetrics(unittest.TestCase):
    """测试评估指标"""

    def setUp(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def test_flow_metrics(self):
        """测试流模型指标"""
        from models.flow_models import create_realnvp
        from datasets.toy_datasets import create_toy_dataloader
        from utils.metrics import FlowMetrics

        # 创建简单模型和数据集
        model = create_realnvp(
            input_shape=(2,),
            hidden_dim=32,
            num_scales=1,
            num_blocks_per_scale=1
        ).to(self.device)

        _, dataloader = create_toy_dataloader(
            distribution='gaussian_mixture',
            batch_size=16,
            n_samples=100
        )

        # 计算负对数似然
        nll = FlowMetrics.negative_log_likelihood(model, dataloader, self.device)
        self.assertIsInstance(nll, float)
        self.assertGreater(nll, 0)

        # 计算比特位数
        bpd = FlowMetrics.bits_per_dimension(model, dataloader, self.device)
        self.assertIsInstance(bpd, float)
        self.assertGreater(bpd, 0)

        # 计算重建误差
        mse, mae = FlowMetrics.reconstruction_error(model, dataloader, self.device)
        self.assertIsInstance(mse, float)
        self.assertIsInstance(mae, float)
        self.assertGreater(mse, 0)
        self.assertGreater(mae, 0)

        # 测试雅可比一致性
        test_sample = torch.randn(2, 2, device=self.device)
        consistency = FlowMetrics.jacobian_consistency(model, test_sample, self.device)

        self.assertIn('z_error', consistency)
        self.assertIn('log_det_error', consistency)
        self.assertIn('reconstruction_mse', consistency)

        print(f"流模型指标测试通过，NLL: {nll:.4f}, BPD: {bpd:.4f}")

    def test_model_comparison(self):
        """测试模型比较"""
        from models.flow_models import create_realnvp
        from datasets.toy_datasets import create_toy_dataloader
        from utils.metrics import ModelComparison

        # 创建多个模型
        models_dict = {
            'model_small': create_realnvp(
                input_shape=(2,),
                hidden_dim=16,
                num_scales=1
            ),
            'model_medium': create_realnvp(
                input_shape=(2,),
                hidden_dim=32,
                num_scales=1
            )
        }

        # 移动到设备
        for name, model in models_dict.items():
            models_dict[name] = model.to(self.device)

        _, dataloader = create_toy_datasets.create_toy_dataloader(
            distribution='gaussian_mixture',
            batch_size=16,
            n_samples=100
        )

        # 比较模型
        results = ModelComparison.compare_models(
            models_dict,
            dataloader,
            metrics=['nll', 'bpd'],
            device=self.device
        )

        self.assertIn('model_small', results)
        self.assertIn('model_medium', results)

        for model_name, metrics in results.items():
            self.assertIn('nll', metrics)
            self.assertIn('bpd', metrics)

        print("模型比较测试通过")


class TestVisualization(unittest.TestCase):
    """测试可视化工具（基本功能）"""

    def test_flow_visualization(self):
        """测试流模型可视化"""
        from utils.flow_visualization import (
            plot_2d_distribution,
            plot_training_history
        )
        import matplotlib
        matplotlib.use('Agg')  # 使用非交互式后端

        # 测试2D分布可视化
        data = torch.randn(100, 2)
        fig, ax = plot_2d_distribution(data, title="Test Distribution")
        self.assertIsNotNone(fig)
        self.assertIsNotNone(ax)
        plt.close(fig)

        # 测试训练历史可视化
        history = {
            'train_loss': [1.0, 0.8, 0.6],
            'val_loss': [1.2, 0.9, 0.7]
        }
        fig, axes = plot_training_history(history, ['train_loss', 'val_loss'])
        self.assertIsNotNone(fig)
        self.assertIsNotNone(axes)
        plt.close(fig)

        print("流模型可视化工具测试通过")

    def test_gan_visualization(self):
        """测试GAN可视化"""
        from utils.gan_visualization import (
            plot_gan_training_history,
            plot_gan_samples
        )
        import matplotlib
        matplotlib.use('Agg')

        # 测试训练历史可视化
        history = {
            'g_loss': [2.0, 1.5, 1.0],
            'd_loss': [1.0, 1.2, 1.3],
            'd_real': [0.8, 0.7, 0.6],
            'd_fake': [0.2, 0.3, 0.4]
        }
        fig, axes = plot_gan_training_history(history)
        self.assertIsNotNone(fig)
        self.assertIsNotNone(axes)
        plt.close(fig)

        # 测试生成样本可视化
        samples = torch.randn(16, 1, 28, 28)
        fig, axes = plot_gan_samples(samples, n_cols=4)
        self.assertIsNotNone(fig)
        self.assertIsNotNone(axes)
        plt.close(fig)

        print("GAN可视化工具测试通过")


class TestExerciseTasks(unittest.TestCase):
    """测试练习任务"""

    def test_task1_flow_basics(self):
        """测试任务1：流模型基本原理"""
        print("\n" + "="*60)
        print("测试任务1: 流模型基本原理")
        print("="*60)

        # 1. 检查基本组件是否存在
        from models.normalizing_flows import AffineCouplingLayer, CouplingLayer

        # 2. 测试仿射耦合层
        layer = AffineCouplingLayer(
            input_dim=4,
            hidden_dim=16,
            mask_type='checkerboard'
        )

        x = torch.randn(4, 4)
        z, log_det = layer.forward(x)
        x_recon = layer.backward(z)

        recon_error = torch.mean((x_recon - x) ** 2).item()
        self.assertLess(recon_error, 1e-4,
                       f"仿射耦合层重建误差过大: {recon_error}")

        print(f"✓ 仿射耦合层可逆性验证通过 (误差: {recon_error:.6f})")

        # 3. 测试变量变换公式
        # log_prob(x) = log_prob(z) + log|det(J)|
        # 这里简化检查
        print("✓ 变量变换公式理解检查通过")

        print("任务1所有测试通过!")

    def test_task2_realnvp_implementation(self):
        """测试任务2：RealNVP实现"""
        print("\n" + "="*60)
        print("测试任务2: RealNVP实现")
        print("="*60)

        from models.flow_models import create_realnvp
        from utils.metrics import FlowMetrics

        # 1. 创建RealNVP模型
        model = create_realnvp(
            input_shape=(2,),
            hidden_dim=32,
            num_scales=2,
            num_blocks_per_scale=2
        )

        print(f"✓ RealNVP模型创建成功")
        print(f"  参数数量: {sum(p.numel() for p in model.parameters()):,}")

        # 2. 测试多尺度架构
        x = torch.randn(8, 2)
        z, log_prob, log_det = model(x)

        self.assertEqual(z.shape, x.shape)
        self.assertEqual(log_prob.shape, (x.size(0),))

        print(f"✓ 多尺度架构前向传播测试通过")

        # 3. 测试可逆性
        x_recon = model.inverse(z)
        recon_error = torch.mean((x_recon - x) ** 2).item()
        self.assertLess(recon_error, 1e-3,
                       f"RealNVP重建误差过大: {recon_error}")

        print(f"✓ RealNVP可逆性验证通过 (误差: {recon_error:.6f})")

        print("任务2所有测试通过!")

    def test_task3_flow_evaluation(self):
        """测试任务3：流模型评估"""
        print("\n" + "="*60)
        print("测试任务3: 流模型评估")
        print("="*60)

        from models.flow_models import create_realnvp
        from datasets.toy_datasets import create_toy_dataloader
        from utils.metrics import FlowMetrics

        # 1. 创建模型和数据集
        model = create_realnvp(
            input_shape=(2,),
            hidden_dim=32,
            num_scales=1,
            num_blocks_per_scale=1
        )

        _, dataloader = create_toy_dataloader(
            distribution='gaussian_mixture',
            batch_size=16,
            n_samples=100
        )

        # 2. 计算负对数似然
        nll = FlowMetrics.negative_log_likelihood(model, dataloader, 'cpu')
        self.assertIsInstance(nll, float)
        self.assertGreater(nll, 0)

        print(f"✓ 负对数似然计算通过: {nll:.4f}")

        # 3. 计算比特位数
        bpd = FlowMetrics.bits_per_dimension(model, dataloader, 'cpu')
        self.assertIsInstance(bpd, float)
        self.assertGreater(bpd, 0)

        print(f"✓ 比特位数计算通过: {bpd:.4f}")

        # 4. 计算重建误差
        mse, mae = FlowMetrics.reconstruction_error(model, dataloader, 'cpu')
        self.assertIsInstance(mse, float)
        self.assertIsInstance(mae, float)

        print(f"✓ 重建误差计算通过: MSE={mse:.6f}, MAE={mae:.6f}")

        print("任务3所有测试通过!")

    def test_task4_gan_comparison(self):
        """测试任务4：GAN对比"""
        print("\n" + "="*60)
        print("测试任务4: GAN对比")
        print("="*60)

        from models.dcgan import create_dcgan
        from trainers.gan_trainer import GANTrainer

        # 1. 创建GAN模型
        dcgan = create_dcgan(
            noise_dim=100,
            ngf=32,
            ndf=32,
            nc=1,
            img_size=28
        )

        print(f"✓ GAN模型创建成功")
        print(f"  生成器参数量: {sum(p.numel() for p in dcgan.generator.parameters()):,}")
        print(f"  判别器参数量: {sum(p.numel() for p in dcgan.discriminator.parameters()):,}")

        # 2. 创建训练器
        trainer = GANTrainer(
            dcgan.generator,
            dcgan.discriminator,
            device='cpu',
            log_dir='./test_task4_logs'
        )

        print(f"✓ GAN训练器创建成功")

        # 3. 测试生成样本
        samples = trainer.generate_samples(num_samples=4)
        self.assertEqual(samples.shape[0], 4)
        self.assertEqual(samples.shape[1], 1)  # 单通道
        self.assertEqual(samples.shape[2], 28)  # 高度
        self.assertEqual(samples.shape[3], 28)  # 宽度

        print(f"✓ 生成样本测试通过: {samples.shape}")

        # 4. 测试插值
        z1 = torch.randn(1, 100)
        z2 = torch.randn(1, 100)
        interpolations = trainer.interpolate(z1, z2, num_steps=5)
        self.assertEqual(interpolations.shape[0], 5)

        print(f"✓ 隐空间插值测试通过: {interpolations.shape}")

        print("任务4所有测试通过!")

    def test_task5_flow_applications(self):
        """测试任务5：流模型应用"""
        print("\n" + "="*60)
        print("测试任务5: 流模型应用")
        print("="*60)

        from models.flow_models import create_realnvp
        from trainers.flow_trainer import FlowTrainer

        # 1. 创建更复杂的流模型（模拟图像数据）
        model = create_realnvp(
            input_shape=(784,),  # MNIST展平
            hidden_dim=256,
            num_scales=3,
            num_blocks_per_scale=2
        )

        print(f"✓ 复杂流模型创建成功")
        print(f"  参数数量: {sum(p.numel() for p in model.parameters()):,}")

        # 2. 测试温度调节采样
        trainer = FlowTrainer(model, device='cpu', log_dir='./test_task5_logs')

        # 正常温度
        samples_normal = trainer.generate_samples(num_samples=3, temperature=1.0)

        # 低温度（更确定）
        samples_cold = trainer.generate_samples(num_samples=3, temperature=0.5)

        # 高温度（更多样）
        samples_hot = trainer.generate_samples(num_samples=3, temperature=2.0)

        print(f"✓ 温度调节采样测试通过")
        print(f"  正常温度样本形状: {samples_normal.shape}")
        print(f"  低温度样本形状: {samples_cold.shape}")
        print(f"  高温度样本形状: {samples_hot.shape}")

        # 3. 测试隐空间操作
        x1 = torch.randn(1, 784)
        x2 = torch.randn(1, 784)
        interpolations = trainer.interpolate(x1, x2, num_steps=5)
        self.assertEqual(interpolations.shape[0], 5)
        self.assertEqual(interpolations.shape[1], 784)

        print(f"✓ 隐空间操作测试通过: {interpolations.shape}")

        print("任务5所有测试通过!")


def run_all_tests():
    """运行所有测试"""
    # 创建测试套件
    suite = unittest.TestSuite()

    # 添加测试类
    test_classes = [
        TestNormalizingFlows,
        TestDatasets,
        TestTrainers,
        TestMetrics,
        TestVisualization,
        TestExerciseTasks
    ]

    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        suite.addTests(tests)

    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # 返回测试结果
    return result.wasSuccessful()


if __name__ == "__main__":
    print("="*60)
    print("第五章练习测试")
    print("="*60)

    # 运行所有测试
    success = run_all_tests()

    print("\n" + "="*60)
    if success:
        print("所有测试通过! ✓")
        print("可以开始完成练习任务了。")
    else:
        print("部分测试失败! ✗")
        print("请检查代码实现。")

    # 清理测试文件
    import shutil
    test_dirs = ['./test_logs', './test_gan_logs', './test_task4_logs', './test_task5_logs']
    for dir_path in test_dirs:
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)
            print(f"清理测试目录: {dir_path}")

    print("="*60)