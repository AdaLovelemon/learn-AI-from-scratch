"""
第四章主实验：自定义优化器与变分自编码器
运行对比实验：前向KL vs 反向KL，AdaNAG vs Adam
"""

import torch
import numpy as np
import yaml
import os
import sys
import argparse
from pathlib import Path

# 添加当前目录到路径，以便导入模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from datasets.gaussian_mixture import GaussianMixtureDataset, plot_heatmap
from models.vae import VAE
from trainers.vae_trainer import VAETrainer
from utils.visualization import (
    plot_training_history,
    plot_generated_vs_real,
    plot_latent_space,
    plot_reconstruction_quality,
    plot_kl_comparison
)


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def setup_experiment(config):
    """设置实验环境"""
    # 设置随机种子
    seed = config.get('experiment', {}).get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # 创建输出目录
    output_config = config.get('output', {})
    for key in output_config:
        if 'dir' in key or 'path' in key:
            path = output_config[key]
            if isinstance(path, str) and not path.startswith('.'):
                # 如果是相对路径，创建目录
                os.makedirs(path, exist_ok=True)

    # 设备设置
    device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    print(f"随机种子: {seed}")

    return device


def create_datasets(config):
    """创建数据集"""
    dataset_config = config.get('dataset', {})

    # 总样本数
    n_samples = dataset_config.get('n_samples', 10000)
    train_split = dataset_config.get('train_split', 0.8)
    val_split = dataset_config.get('val_split', 0.1)
    test_split = dataset_config.get('test_split', 0.1)

    # 计算各数据集大小
    n_train = int(n_samples * train_split)
    n_val = int(n_samples * val_split)
    n_test = n_samples - n_train - n_val

    print(f"数据集大小: 训练集={n_train}, 验证集={n_val}, 测试集={n_test}")

    # 创建数据集（使用不同的种子）
    train_dataset = GaussianMixtureDataset(n_samples=n_train, seed=42)
    val_dataset = GaussianMixtureDataset(n_samples=n_val, seed=43)
    test_dataset = GaussianMixtureDataset(n_samples=n_test, seed=44)

    return train_dataset, val_dataset, test_dataset


def create_model(config):
    """创建模型"""
    model_config = config.get('model', {})

    model_type = model_config.get('type', 'vae')
    input_dim = model_config.get('input_dim', 2)
    hidden_dim = model_config.get('hidden_dim', 128)
    latent_dim = model_config.get('latent_dim', 10)

    if model_type == 'vae':
        model = VAE(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim
        )
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    print(f"创建模型: {model_type}")
    print(f"输入维度: {input_dim}, 隐藏维度: {hidden_dim}, 潜在维度: {latent_dim}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    return model


def run_experiment(config, experiment_name, experiment_config):
    """运行单个实验"""
    print(f"\n{'='*60}")
    print(f"运行实验: {experiment_name}")
    print(f"{'='*60}")

    # 合并配置
    exp_config = config.copy()
    for key, value in experiment_config.items():
        # 深度合并字典
        if isinstance(value, dict) and key in exp_config and isinstance(exp_config[key], dict):
            exp_config[key].update(value)
        else:
            exp_config[key] = value

    # 设置实验特定的输出目录
    output_dir = os.path.join(exp_config.get('output', {}).get('dir', './output'), experiment_name)
    exp_config['output']['dir'] = output_dir
    exp_config['output']['model_save_path'] = os.path.join(output_dir, 'best_model.pth')
    exp_config['output']['log_file'] = os.path.join(output_dir, 'training_log.json')

    os.makedirs(output_dir, exist_ok=True)

    # 创建数据集和模型
    train_dataset, val_dataset, test_dataset = create_datasets(exp_config)
    model = create_model(exp_config)

    # 创建训练器
    trainer_config = {
        'device': exp_config.get('device', 'cpu'),
        'batch_size': exp_config.get('dataset', {}).get('batch_size', 64),
        'num_workers': exp_config.get('dataset', {}).get('num_workers', 2),
        'learning_rate': exp_config.get('optimizer', {}).get('learning_rate', 0.001),
        'optimizer': exp_config.get('optimizer', {}).get('type', 'adanag'),
        'betas': exp_config.get('optimizer', {}).get('betas', [0.9, 0.999]),
        'eps': exp_config.get('optimizer', {}).get('eps', 1e-8),
        'weight_decay': exp_config.get('optimizer', {}).get('weight_decay', 0),
        'epochs': exp_config.get('training', {}).get('epochs', 100),
        'recon_loss_type': exp_config.get('loss', {}).get('recon_loss_type', 'mse'),
        'kl_mode': exp_config.get('loss', {}).get('kl_mode', 'standard'),
        'kl_weight': exp_config.get('loss', {}).get('kl_weight', 1.0),
        'forward_kl_weight': exp_config.get('loss', {}).get('forward_kl_weight', 1.0),
        'reverse_kl_weight': exp_config.get('loss', {}).get('reverse_kl_weight', 1.0),
        'save_interval': exp_config.get('training', {}).get('save_interval', 10),
        'eval_interval': exp_config.get('training', {}).get('eval_interval', 5),
        'output_dir': output_dir
    }

    trainer = VAETrainer(model, train_dataset, val_dataset, trainer_config)

    # 训练
    train_losses, val_losses = trainer.train()

    # 生成样本
    generated_samples = trainer.generate_samples(n_samples=1000)
    real_samples = test_dataset.data.numpy()[:1000]

    # 保存实验结果
    results = {
        'experiment_name': experiment_name,
        'config': trainer_config,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'recon_losses': trainer.recon_losses,
        'kl_losses': trainer.kl_losses,
        'best_val_loss': trainer.best_val_loss,
        'generated_samples': generated_samples.tolist(),
        'real_samples': real_samples.tolist()
    }

    # 保存到文件
    results_path = os.path.join(output_dir, 'results.json')
    import json
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x)

    print(f"实验结果已保存到: {results_path}")

    return results, trainer, test_dataset


def visualize_results(results, trainer, test_dataset, config, experiment_name):
    """可视化实验结果"""
    print(f"\n生成可视化结果: {experiment_name}")

    output_dir = os.path.join(config.get('output', {}).get('dir', './output'), experiment_name)
    figures_dir = os.path.join(output_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)

    viz_config = config.get('visualization', {})

    # 训练历史
    if viz_config.get('plot_training_history', True):
        fig = plot_training_history(
            results['train_losses'],
            results['val_losses'],
            results['recon_losses'],
            results['kl_losses'],
            save_path=os.path.join(figures_dir, 'training_history.png'),
            show=False
        )

    # 生成样本对比
    if viz_config.get('plot_generated_samples', True):
        real_data = np.array(results['real_samples'])
        generated_data = np.array(results['generated_samples'])
        fig = plot_generated_vs_real(
            real_data, generated_data,
            title=f'生成样本对比 - {experiment_name}',
            save_path=os.path.join(figures_dir, 'generated_vs_real.png'),
            show=False
        )

    # 重建质量
    if viz_config.get('plot_reconstruction_quality', True):
        # 创建测试数据加载器
        from torch.utils.data import DataLoader
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        fig = plot_reconstruction_quality(
            trainer.model,
            test_loader,
            device=trainer.device,
            n_examples=min(viz_config.get('n_examples', 10), 10),
            save_path=os.path.join(figures_dir, 'reconstruction_quality.png'),
            show=False
        )

    print(f"可视化结果已保存到: {figures_dir}")


def run_kl_comparison(config):
    """运行KL散度对比实验"""
    print("\n" + "="*60)
    print("KL散度对比实验: 前向KL vs 反向KL")
    print("="*60)

    experiment_settings = config.get('experiment_settings', {})
    if not experiment_settings.get('compare_kl_modes', False):
        print("KL对比实验未启用")
        return

    forward_config = experiment_settings.get('forward_kl_experiment', {})
    reverse_config = experiment_settings.get('reverse_kl_experiment', {})

    # 运行前向KL实验
    forward_results, forward_trainer, forward_test_dataset = run_experiment(
        config, 'forward_kl', forward_config
    )
    visualize_results(forward_results, forward_trainer, forward_test_dataset, config, 'forward_kl')

    # 运行反向KL实验
    reverse_results, reverse_trainer, reverse_test_dataset = run_experiment(
        config, 'reverse_kl', reverse_config
    )
    visualize_results(reverse_results, reverse_trainer, reverse_test_dataset, config, 'reverse_kl')

    # 对比可视化
    figures_dir = os.path.join(config.get('output', {}).get('dir', './output'), 'comparison')
    os.makedirs(figures_dir, exist_ok=True)

    fig = plot_kl_comparison(
        forward_results, reverse_results,
        save_path=os.path.join(figures_dir, 'kl_comparison.png'),
        show=False
    )

    print(f"\nKL对比实验完成!")
    print(f"前向KL最佳验证损失: {forward_results['best_val_loss']:.4f}")
    print(f"反向KL最佳验证损失: {reverse_results['best_val_loss']:.4f}")


def run_optimizer_comparison(config):
    """运行优化器对比实验"""
    print("\n" + "="*60)
    print("优化器对比实验: AdaNAG vs Adam")
    print("="*60)

    experiment_settings = config.get('experiment_settings', {})
    if not experiment_settings.get('compare_optimizers', False):
        print("优化器对比实验未启用")
        return

    adanag_config = experiment_settings.get('adanag_experiment', {})
    adam_config = experiment_settings.get('adam_experiment', {})

    # 运行AdaNAG实验
    adanag_config['optimizer'] = {'type': 'adanag'}
    adanag_results, adanag_trainer, adanag_test_dataset = run_experiment(
        config, 'adanag', adanag_config
    )
    visualize_results(adanag_results, adanag_trainer, adanag_test_dataset, config, 'adanag')

    # 运行Adam实验
    adam_config['optimizer'] = {'type': 'adam'}
    adam_results, adam_trainer, adam_test_dataset = run_experiment(
        config, 'adam', adam_config
    )
    visualize_results(adam_results, adam_trainer, adam_test_dataset, config, 'adam')

    print(f"\n优化器对比实验完成!")
    print(f"AdaNAG最佳验证损失: {adanag_results['best_val_loss']:.4f}")
    print(f"Adam最佳验证损失: {adam_results['best_val_loss']:.4f}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='运行VAE实验')
    parser.add_argument('--config', type=str, default='configs/experiment.yaml',
                       help='配置文件路径')
    parser.add_argument('--experiment', type=str, choices=['all', 'kl', 'optimizer', 'single'],
                       default='all', help='实验类型')
    parser.add_argument('--single-config', type=str, help='单实验配置JSON字符串')
    args = parser.parse_args()

    # 加载配置
    config_path = args.config
    if not os.path.exists(config_path):
        print(f"配置文件不存在: {config_path}")
        return

    config = load_config(config_path)
    print(f"加载配置: {config_path}")

    # 设置实验环境
    device = setup_experiment(config)
    config['device'] = device

    # 运行实验
    if args.experiment == 'all':
        # 运行所有实验
        run_kl_comparison(config)
        run_optimizer_comparison(config)

        # 运行默认实验
        print("\n" + "="*60)
        print("默认实验")
        print("="*60)
        default_results, default_trainer, default_test_dataset = run_experiment(
            config, 'default', {}
        )
        visualize_results(default_results, default_trainer, default_test_dataset, config, 'default')

    elif args.experiment == 'kl':
        run_kl_comparison(config)
    elif args.experiment == 'optimizer':
        run_optimizer_comparison(config)
    elif args.experiment == 'single':
        if args.single_config:
            import json
            single_config = json.loads(args.single_config)
            experiment_name = single_config.get('name', 'single_experiment')
            results, trainer, test_dataset = run_experiment(
                config, experiment_name, single_config
            )
            visualize_results(results, trainer, test_dataset, config, experiment_name)
        else:
            print("单实验需要提供--single-config参数")

    print("\n" + "="*60)
    print("所有实验完成!")
    print("="*60)


if __name__ == "__main__":
    main()