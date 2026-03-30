#!/usr/bin/env python3
"""
流模型主实验脚本。
支持RealNVP、Glow等流模型的训练、评估和可视化。
同时包含GAN对比实验。
"""

import os
import sys
import yaml
import torch
import numpy as np
from pathlib import Path
import argparse
import random
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.flow_models import create_realnvp, create_glow
from models.gan import create_gan
from models.dcgan import create_dcgan
from datasets.toy_datasets import create_toy_dataloader
from datasets.image_dataset import create_image_dataloader
from trainers.flow_trainer import create_flow_trainer
from trainers.gan_trainer import create_gan_trainer
from utils.metrics import FlowMetrics, GANMetrics, ModelComparison
from utils.flow_visualization import (
    plot_2d_distribution,
    plot_density_heatmap,
    plot_generated_vs_real,
    plot_latent_space,
    plot_interpolation,
    plot_training_history,
    plot_flow_transformation,
    plot_model_comparison
)
from utils.gan_visualization import (
    plot_gan_training_history,
    plot_gan_samples,
    plot_gan_comparison
)


def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def create_directories(config):
    """创建必要的目录"""
    dirs = [
        config['experiment']['log_dir'],
        config['experiment']['checkpoint_dir'],
        config['experiment']['result_dir'],
        config['dataset'].get('data_dir', './data')
    ]

    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"创建目录: {dir_path}")


def create_dataset(config):
    """创建数据集"""
    dataset_name = config['dataset']['name']

    if dataset_name == 'toy':
        # 创建玩具数据集
        toy_type = config['dataset'].get('toy_type', 'gaussian_mixture')
        batch_size = config['dataset']['train_batch_size']

        train_dataset, train_loader = create_toy_dataloader(
            distribution=toy_type,
            batch_size=batch_size,
            n_samples=5000,
            train=True
        )

        test_dataset, test_loader = create_toy_dataloader(
            distribution=toy_type,
            batch_size=batch_size,
            n_samples=1000,
            train=False
        )

        print(f"创建玩具数据集: {toy_type}")
        print(f"训练样本数: {len(train_dataset)}")
        print(f"测试样本数: {len(test_dataset)}")

        return train_dataset, train_loader, test_dataset, test_loader

    elif dataset_name in ['mnist', 'cifar10']:
        # 创建图像数据集
        data_dir = config['dataset']['data_dir']
        train_batch_size = config['dataset']['train_batch_size']
        test_batch_size = config['dataset']['test_batch_size']
        num_workers = config['dataset']['num_workers']

        # 训练数据
        train_dataset, train_loader = create_image_dataloader(
            dataset_name=dataset_name,
            batch_size=train_batch_size,
            train=True,
            download=True,
            data_dir=data_dir,
            num_workers=num_workers,
            dequantization=config['dataset'].get('dequantization', True),
            logit_transform=config['dataset'].get('logit_transform', True),
            logit_scale=config['dataset'].get('logit_scale', 0.05)
        )

        # 测试数据
        test_dataset, test_loader = create_image_dataloader(
            dataset_name=dataset_name,
            batch_size=test_batch_size,
            train=False,
            download=True,
            data_dir=data_dir,
            num_workers=num_workers,
            dequantization=config['dataset'].get('dequantization', True),
            logit_transform=config['dataset'].get('logit_transform', True),
            logit_scale=config['dataset'].get('logit_scale', 0.05)
        )

        print(f"创建图像数据集: {dataset_name}")
        print(f"训练样本数: {len(train_dataset)}")
        print(f"测试样本数: {len(test_dataset)}")

        return train_dataset, train_loader, test_dataset, test_loader

    else:
        raise ValueError(f"未知数据集: {dataset_name}")


def create_model(config, input_shape=None):
    """创建模型"""
    model_type = config['model']['type']

    if model_type == 'realnvp':
        model_config = config['model']['realnvp']
        if input_shape is not None:
            model_config['input_shape'] = input_shape

        model = create_realnvp(**model_config)
        print(f"创建RealNVP模型: {model_config}")

    elif model_type == 'glow':
        model_config = config['model']['glow']
        if input_shape is not None:
            model_config['input_shape'] = input_shape

        model = create_glow(**model_config)
        print(f"创建Glow模型: {model_config}")

    elif model_type == 'gan':
        model_config = config['model']['gan']

        model = create_gan(**model_config)
        print(f"创建GAN模型: {model_config}")

    elif model_type == 'dcgan':
        model_config = config['model']['gan']

        model = create_dcgan(**model_config)
        print(f"创建DCGAN模型: {model_config}")

    else:
        raise ValueError(f"未知模型类型: {model_type}")

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    return model


def run_flow_experiment(config, train_loader, val_loader, test_loader, result_dir):
    """运行流模型实验"""
    print("\n" + "="*60)
    print("流模型实验")
    print("="*60)

    # 创建模型
    model = create_model(config)

    # 创建训练器
    trainer_config = config['training']['flow']
    trainer = create_flow_trainer(
        model,
        device=config['experiment']['device'],
        lr=trainer_config['lr'],
        weight_decay=trainer_config['weight_decay'],
        grad_clip=trainer_config['grad_clip'],
        log_dir=config['experiment']['log_dir']
    )

    # 训练模型
    print("\n开始训练...")
    history = trainer.train(
        train_loader, val_loader,
        num_epochs=trainer_config['epochs'],
        save_freq=10,
        verbose=True
    )

    # 评估模型
    print("\n评估模型...")
    metrics = trainer.evaluate(test_loader, compute_bpd=True)

    print(f"测试NLL: {metrics['nll']:.4f}")
    if metrics['bpd'] is not None:
        print(f"比特位数 (BPD): {metrics['bpd']:.4f}")

    # 生成样本
    print("\n生成样本...")
    num_samples = config['evaluation']['num_samples']
    samples = trainer.generate_samples(num_samples)

    # 可视化
    if config['visualization']['plot_training_history']:
        print("绘制训练历史...")
        fig, axes = plot_training_history(
            history,
            metrics=['train_loss', 'val_loss'],
            figsize=(10, 4)
        )
        fig.savefig(os.path.join(result_dir, 'training_history.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)

    if config['visualization']['plot_generated_samples'] and config['dataset']['name'] == 'toy':
        print("绘制生成样本...")
        # 收集真实样本
        real_samples = []
        for data in test_loader:
            if isinstance(data, (list, tuple)):
                real_samples.append(data[0])
            else:
                real_samples.append(data)
            if sum(s.size(0) for s in real_samples) >= 1000:
                break

        real_samples = torch.cat(real_samples, dim=0)[:1000]
        generated_samples = samples[:1000]

        fig, axes = plot_generated_vs_real(real_samples, generated_samples)
        fig.savefig(os.path.join(result_dir, 'generated_vs_real.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)

    return model, trainer, history, metrics


def run_gan_experiment(config, train_loader, val_loader, test_loader, result_dir):
    """运行GAN实验（对比实验）"""
    print("\n" + "="*60)
    print("GAN对比实验")
    print("="*60)

    # 创建GAN模型
    gan_config = config['model']['gan']

    if gan_config.get('gan_type', 'standard') == 'standard':
        gan = create_gan(
            noise_dim=gan_config['noise_dim'],
            ngf=gan_config['ngf'],
            ndf=gan_config['ndf']
        )
    else:
        # 使用DCGAN
        gan = create_dcgan(
            noise_dim=gan_config['noise_dim'],
            ngf=gan_config['ngf'],
            ndf=gan_config['ndf'],
            nc=1 if config['dataset']['name'] == 'mnist' else 3,
            img_size=config['dataset']['image_size']
        )

    # 创建训练器
    training_config = config['training']['gan']
    trainer = create_gan_trainer(
        gan.generator,
        gan.discriminator,
        gan_type=gan_config.get('gan_type', 'standard'),
        device=config['experiment']['device'],
        g_lr=training_config['g_lr'],
        d_lr=training_config['d_lr'],
        beta1=training_config['beta1'],
        beta2=training_config['beta2'],
        lambda_gp=training_config.get('lambda_gp', 10.0),
        n_critic=training_config.get('n_critic', 5),
        log_dir=os.path.join(config['experiment']['log_dir'], 'gan')
    )

    # 训练GAN
    print("\n开始训练GAN...")
    history = trainer.train(
        train_loader, val_loader,
        num_epochs=training_config['epochs'],
        save_freq=10,
        verbose=True
    )

    # 可视化训练历史
    if config['visualization']['plot_training_history']:
        print("绘制GAN训练历史...")
        fig, axes = plot_gan_training_history(history, figsize=(12, 4))
        fig.savefig(os.path.join(result_dir, 'gan_training_history.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)

    # 生成样本
    print("\n生成GAN样本...")
    num_samples = min(64, config['evaluation']['num_samples'])
    gan_samples = trainer.generate_samples(num_samples)

    if config['visualization']['plot_generated_samples']:
        print("绘制GAN生成样本...")
        fig, axes = plot_gan_samples(gan_samples, n_cols=8, figsize=(12, 12))
        fig.savefig(os.path.join(result_dir, 'gan_generated_samples.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)

    return trainer, history


def compare_models(config, models_dict, test_loader, result_dir):
    """比较多个模型"""
    print("\n" + "="*60)
    print("模型比较")
    print("="*60)

    device = config['experiment']['device']

    # 计算流模型指标
    flow_metrics = {}
    for name, model in models_dict.items():
        if hasattr(model, 'base_dist'):  # 流模型
            metrics = FlowMetrics.negative_log_likelihood(model, test_loader, device)
            flow_metrics[name] = metrics
            print(f"{name} NLL: {metrics:.4f}")

    # 可视化比较
    if config['visualization']['plot_2d_distribution'] and config['dataset']['name'] == 'toy':
        print("绘制模型比较图...")

        # 收集真实样本
        real_samples = []
        for data in test_loader:
            if isinstance(data, (list, tuple)):
                real_samples.append(data[0])
            else:
                real_samples.append(data)
            if sum(s.size(0) for s in real_samples) >= 1000:
                break

        real_samples = torch.cat(real_samples, dim=0)[:1000]

        # 绘制比较图
        fig, axes = plot_model_comparison(
            models_dict, real_samples,
            n_samples=1000,
            figsize=(15, 5)
        )
        fig.savefig(os.path.join(result_dir, 'model_comparison.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)

    return flow_metrics


def run_task1(config, train_loader, val_loader, test_loader, result_dir):
    """任务1：流模型基本原理与实现"""
    print("\n" + "="*60)
    print("任务1：流模型基本原理与实现")
    print("="*60)

    # 创建简单流模型
    from models.normalizing_flows import AffineCouplingLayer

    # 测试仿射耦合层
    print("1. 测试仿射耦合层...")
    coupling_layer = AffineCouplingLayer(
        input_dim=2,
        hidden_dim=32,
        mask_type='checkerboard'
    )

    # 测试前向/反向变换
    test_input = torch.randn(4, 2)
    z, log_det = coupling_layer.forward(test_input)
    x_recon, _ = coupling_layer.inverse(z)

    reconstruction_error = torch.mean((x_recon - test_input) ** 2).item()
    print(f"重建误差: {reconstruction_error:.6f}")

    # 测试可逆性
    print("2. 测试可逆性...")
    from models.flow_models import create_simple_flow

    simple_flow = create_simple_flow(
        input_dim=2,
        hidden_dim=32,
        num_blocks=3
    )

    # 前向变换
    z, log_prob, log_det = simple_flow(test_input)

    # 反向变换
    x_recon = simple_flow.inverse(z)

    recon_error = torch.mean((x_recon - test_input) ** 2).item()
    print(f"简单流模型重建误差: {recon_error:.6f}")

    # 可视化流变换
    if config['visualization']['plot_flow_transformation']:
        print("3. 可视化流变换...")
        fig, axes = plot_flow_transformation(
            simple_flow,
            data=None,
            n_points=500,
            x_range=(-3, 3),
            y_range=(-3, 3)
        )
        fig.savefig(os.path.join(result_dir, 'flow_transformation.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)

    print("✓ 任务1完成")


def run_task2(config, train_loader, val_loader, test_loader, result_dir):
    """任务2：RealNVP模型训练与评估"""
    print("\n" + "="*60)
    print("任务2：RealNVP模型训练与评估")
    print("="*60)

    # 临时修改配置为RealNVP
    config_copy = config.copy()
    config_copy['model']['type'] = 'realnvp'

    # 运行RealNVP实验
    model, trainer, history, metrics = run_flow_experiment(
        config_copy, train_loader, val_loader, test_loader, result_dir
    )

    # 额外评估：计算BPD
    print("\n计算详细评估指标...")
    nll = FlowMetrics.negative_log_likelihood(model, test_loader, config['experiment']['device'])
    bpd = FlowMetrics.bits_per_dimension(model, test_loader, config['experiment']['device'])

    print(f"负对数似然 (NLL): {nll:.4f}")
    print(f"比特位数 (BPD): {bpd:.4f}")

    # 保存结果
    results = {
        'nll': nll,
        'bpd': bpd,
        'model_params': sum(p.numel() for p in model.parameters()),
        'training_epochs': len(history['train_loss'])
    }

    results_path = os.path.join(result_dir, 'task2_results.txt')
    with open(results_path, 'w') as f:
        for key, value in results.items():
            f.write(f"{key}: {value}\n")

    print(f"结果保存到: {results_path}")
    print("✓ 任务2完成")

    return model


def run_task3(config, train_loader, val_loader, test_loader, result_dir):
    """任务3：流模型与GAN对比"""
    print("\n" + "="*60)
    print("任务3：流模型与GAN对比")
    print("="*60)

    # 运行流模型实验
    print("1. 训练流模型...")
    config_flow = config.copy()
    config_flow['model']['type'] = 'realnvp'
    config_flow['training']['flow']['epochs'] = 50  # 减少训练轮次

    flow_model, flow_trainer, flow_history, flow_metrics = run_flow_experiment(
        config_flow, train_loader, val_loader, test_loader,
        os.path.join(result_dir, 'flow')
    )

    # 运行GAN实验
    print("\n2. 训练GAN...")
    config_gan = config.copy()
    config_gan['model']['type'] = 'gan'
    config_gan['training']['gan']['epochs'] = 50

    gan_trainer, gan_history = run_gan_experiment(
        config_gan, train_loader, val_loader, test_loader,
        os.path.join(result_dir, 'gan')
    )

    # 对比生成样本
    print("\n3. 对比生成样本质量...")
    num_samples = 16

    # 流模型生成样本
    flow_samples = flow_trainer.generate_samples(num_samples)

    # GAN生成样本
    gan_samples = gan_trainer.generate_samples(num_samples)

    # 收集真实样本
    real_samples = []
    for data in test_loader:
        if isinstance(data, (list, tuple)):
            real_samples.append(data[0])
        else:
            real_samples.append(data)
        if sum(s.size(0) for s in real_samples) >= num_samples:
            break

    real_samples = torch.cat(real_samples, dim=0)[:num_samples]

    # 可视化对比
    if config['dataset']['name'] == 'toy':
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 真实数据
        plot_2d_distribution(real_samples, ax=axes[0], title="Real Data", color='blue')

        # 流模型生成
        plot_2d_distribution(flow_samples, ax=axes[1], title="Flow Generated", color='red')

        # GAN生成
        plot_2d_distribution(gan_samples, ax=axes[2], title="GAN Generated", color='green')

        fig.suptitle("Flow vs GAN Comparison", fontsize=14)
        fig.savefig(os.path.join(result_dir, 'flow_vs_gan.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)

    print("✓ 任务3完成")

    return flow_model, gan_trainer


def run_task4(config, train_loader, val_loader, test_loader, result_dir):
    """任务4：流模型应用实验"""
    print("\n" + "="*60)
    print("任务4：流模型应用实验")
    print("="*60)

    if config['dataset']['name'] != 'toy':
        print(f"在{config['dataset']['name']}数据集上训练流模型...")

        # 创建更大的模型
        config_copy = config.copy()
        config_copy['model']['realnvp']['hidden_dim'] = 1024
        config_copy['model']['realnvp']['num_scales'] = 3
        config_copy['training']['flow']['epochs'] = 100

        model, trainer, history, metrics = run_flow_experiment(
            config_copy, train_loader, val_loader, test_loader, result_dir
        )

        # 生成图像样本
        num_samples = min(64, config['evaluation']['num_samples'])
        samples = trainer.generate_samples(num_samples)

        # 可视化生成样本
        if config['dataset']['name'] in ['mnist', 'cifar10']:
            print("可视化生成图像...")
            from utils.gan_visualization import plot_gan_samples

            # 调整样本格式
            if samples.shape[1] == 1:  # 单通道
                samples_viz = samples
            else:  # 多通道
                samples_viz = samples

            fig, axes = plot_gan_samples(samples_viz, n_cols=8, figsize=(12, 12))
            fig.savefig(os.path.join(result_dir, 'generated_images.png'), dpi=150, bbox_inches='tight')
            plt.close(fig)

        # 隐空间插值
        print("测试隐空间插值...")
        if hasattr(trainer, 'interpolate'):
            # 选择两个随机样本
            idx1, idx2 = 0, 1
            x1 = test_loader.dataset[idx1][0] if isinstance(test_loader.dataset[idx1], tuple) else test_loader.dataset[idx1]
            x2 = test_loader.dataset[idx2][0] if isinstance(test_loader.dataset[idx2], tuple) else test_loader.dataset[idx2]

            x1 = x1.unsqueeze(0)
            x2 = x2.unsqueeze(0)

            interpolations = trainer.interpolate(x1, x2, num_steps=10)

            # 可视化插值
            fig, axes = plot_interpolation(interpolations, n_cols=10, figsize=(15, 6))
            fig.savefig(os.path.join(result_dir, 'latent_interpolation.png'), dpi=150, bbox_inches='tight')
            plt.close(fig)

    else:
        print("跳过任务4（需要图像数据集）")
        print("请设置 dataset.name 为 'mnist' 或 'cifar10' 来运行此任务")

    print("✓ 任务4完成")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="流模型实验")
    parser.add_argument('--config', type=str, default='configs/experiment.yaml',
                       help='配置文件路径')
    parser.add_argument('--task', type=int, choices=[1, 2, 3, 4, 0], default=0,
                       help='运行特定任务 (0=全部)')
    parser.add_argument('--device', type=str, default=None,
                       help='计算设备 (cuda/cpu)')
    parser.add_argument('--seed', type=int, default=None,
                       help='随机种子')
    parser.add_argument('--no-viz', action='store_true',
                       help='禁用可视化')
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # 覆盖配置参数
    if args.device:
        config['experiment']['device'] = args.device
    if args.seed:
        config['experiment']['seed'] = args.seed
    if args.no_viz:
        config['visualization'] = {k: False for k in config['visualization']}

    # 设置随机种子
    set_seed(config['experiment']['seed'])

    # 创建目录
    create_directories(config)

    # 确定设备
    device = config['experiment']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        print("警告: CUDA不可用，使用CPU")
        device = 'cpu'
        config['experiment']['device'] = 'cpu'

    print(f"使用设备: {device}")

    # 创建数据集
    try:
        train_dataset, train_loader, test_dataset, test_loader = create_dataset(config)
    except Exception as e:
        print(f"创建数据集失败: {e}")
        return

    # 创建验证集（从训练集分割）
    if config['dataset']['name'] == 'toy':
        # 对于玩具数据，使用测试集作为验证集
        val_loader = test_loader
    else:
        # 对于图像数据，分割训练集
        val_size = int(0.1 * len(train_dataset))
        train_size = len(train_dataset) - val_size
        train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=config['dataset']['test_batch_size'],
            shuffle=False
        )

    # 创建结果目录
    result_dir = os.path.join(config['experiment']['result_dir'],
                             f"{config['experiment']['name']}_{config['dataset']['name']}")
    os.makedirs(result_dir, exist_ok=True)

    # 保存配置
    config_path = os.path.join(result_dir, 'experiment_config.yaml')
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    print(f"配置保存到: {config_path}")

    # 运行任务
    try:
        if args.task == 0 or args.task == 1:
            run_task1(config, train_loader, val_loader, test_loader, result_dir)

        if args.task == 0 or args.task == 2:
            run_task2(config, train_loader, val_loader, test_loader, result_dir)

        if args.task == 0 or args.task == 3:
            run_task3(config, train_loader, val_loader, test_loader, result_dir)

        if args.task == 0 or args.task == 4:
            run_task4(config, train_loader, val_loader, test_loader, result_dir)

        print("\n" + "="*60)
        print("所有实验完成!")
        print(f"结果保存到: {result_dir}")
        print("="*60)

    except Exception as e:
        print(f"实验失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())