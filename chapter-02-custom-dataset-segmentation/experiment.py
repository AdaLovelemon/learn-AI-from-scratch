"""
第二章主实验：自定义数据集与图像分割
运行分割实验，包含U-Net模型和Pascal VOC数据集。
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import yaml
import os
import sys
import json
from pathlib import Path

# 添加当前目录到路径，以便导入模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.resnet import create_resnet18
from models.unet import create_unet
from datasets.voc_dataset import load_voc_data, get_voc_transforms
from trainers.segmentation_trainer import SegmentationTrainer
from utils.metrics import calculate_miou, calculate_pixel_accuracy
from utils.segmentation_visualization import (
    visualize_sample,
    visualize_batch,
    plot_training_history,
    plot_confusion_matrix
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


def create_model(config, model_type='unet'):
    """创建模型"""
    model_config = config.get('model', {})

    if model_type == 'unet':
        unet_config = model_config.get('unet', {})
        model = create_unet(
            in_channels=unet_config.get('in_channels', 3),
            num_classes=unet_config.get('num_classes', 21),
            simple=unet_config.get('simple', False)
        )
        print(f"创建模型: U-Net")
        print(f"输入通道: {unet_config.get('in_channels', 3)}")
        print(f"输出类别: {unet_config.get('num_classes', 21)}")
        print(f"特征通道: {unet_config.get('features', [64, 128, 256, 512])}")
    elif model_type == 'resnet':
        resnet_config = model_config.get('resnet', {})
        model = create_resnet18(
            num_classes=resnet_config.get('num_classes', 10)
        )
        print(f"创建模型: ResNet-18")
        print(f"输出类别: {resnet_config.get('num_classes', 10)}")
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
    return model


def create_dataloaders(config, dataset_type='voc'):
    """创建数据加载器"""
    dataset_config = config.get('dataset', {})

    if dataset_type == 'voc':
        voc_config = dataset_config.get('voc', {})
        train_loader, val_loader, train_dataset, val_dataset = load_voc_data(
            root_dir=voc_config.get('root_dir', './VOCdevkit'),
            batch_size=voc_config.get('batch_size', 4),
            image_size=voc_config.get('image_size', 256)
        )
        print(f"数据集: Pascal VOC 2012")
        print(f"训练集大小: {len(train_dataset)}")
        print(f"验证集大小: {len(val_dataset)}")
        print(f"类别数: 21 (20个类别 + 背景)")
    elif dataset_type == 'custom':
        # 自定义数据集（需要实现）
        print("自定义数据集需要额外实现")
        train_loader, val_loader, train_dataset, val_dataset = None, None, None, None
    else:
        raise ValueError(f"不支持的数据集类型: {dataset_type}")

    return train_loader, val_loader, train_dataset, val_dataset


def create_optimizer(model, config, optimizer_type='adam'):
    """创建优化器"""
    optimizer_config = config.get('optimizer', {})

    if optimizer_type == 'sgd':
        sgd_config = optimizer_config.get('sgd', {})
        optimizer = optim.SGD(
            model.parameters(),
            lr=sgd_config.get('lr', 0.01),
            momentum=sgd_config.get('momentum', 0.9),
            weight_decay=sgd_config.get('weight_decay', 0.0005)
        )
        print(f"优化器: SGD, 学习率: {sgd_config.get('lr', 0.01)}")
    elif optimizer_type == 'adam':
        adam_config = optimizer_config.get('adam', {})
        optimizer = optim.Adam(
            model.parameters(),
            lr=adam_config.get('lr', 0.001),
            betas=tuple(adam_config.get('betas', [0.9, 0.999])),
            eps=adam_config.get('eps', 1e-8),
            weight_decay=adam_config.get('weight_decay', 0.0005)
        )
        print(f"优化器: Adam, 学习率: {adam_config.get('lr', 0.001)}")
    else:
        raise ValueError(f"不支持的优化器类型: {optimizer_type}")

    return optimizer


def create_criterion(config):
    """创建损失函数"""
    loss_config = config.get('loss', {})
    loss_type = loss_config.get('type', 'cross_entropy')

    if loss_type == 'cross_entropy':
        cross_entropy_config = loss_config.get('cross_entropy', {})
        criterion = nn.CrossEntropyLoss(
            ignore_index=cross_entropy_config.get('ignore_index', 255),
            reduction=cross_entropy_config.get('reduction', 'mean'),
            label_smoothing=cross_entropy_config.get('label_smoothing', 0.0)
        )
        print(f"损失函数: CrossEntropyLoss (忽略索引: {cross_entropy_config.get('ignore_index', 255)})")
    else:
        raise ValueError(f"不支持的损失函数类型: {loss_type}")

    return criterion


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

    # 获取实验参数
    model_type = experiment_config.get('model_type', 'unet')
    dataset_type = experiment_config.get('dataset_type', 'voc')
    optimizer_type = experiment_config.get('optimizer_type', 'adam')
    epochs = experiment_config.get('epochs', 10)

    # 创建模型和数据加载器
    model = create_model(exp_config, model_type)
    train_loader, val_loader, train_dataset, val_dataset = create_dataloaders(exp_config, dataset_type)

    if train_loader is None or val_loader is None:
        print("数据加载失败，跳过实验")
        return None, None, None

    # 创建训练器
    trainer = SegmentationTrainer(model, device=exp_config.get('device', 'cpu'))

    # 创建优化器和损失函数
    optimizer = create_optimizer(model, exp_config, optimizer_type)
    criterion = create_criterion(exp_config)

    # 可视化样本
    viz_config = exp_config.get('visualization', {})
    if viz_config.get('plot_samples', True) and train_loader is not None:
        try:
            # 获取一个批次
            images, targets = next(iter(train_loader))

            # 可视化批次样本
            if viz_config.get('plot_batch_samples', True):
                visualize_batch(
                    images, targets.squeeze(1),
                    n_samples=min(viz_config.get('n_samples', 4), images.shape[0]),
                    save_path=os.path.join(output_dir, 'batch_samples.png'),
                    show=False
                )
        except Exception as e:
            print(f"可视化样本失败: {e}")

    # 训练
    save_path = exp_config['output']['model_save_path']
    eval_interval = exp_config.get('training', {}).get('eval_interval', 1)

    history = trainer.train(
        train_loader, val_loader,
        criterion, optimizer,
        num_epochs=epochs,
        save_path=save_path,
        eval_interval=eval_interval
    )

    # 保存实验结果
    results = {
        'experiment_name': experiment_name,
        'model_type': model_type,
        'dataset_type': dataset_type,
        'optimizer_type': optimizer_type,
        'epochs': epochs,
        'train_losses': history['train_losses'],
        'train_ious': history['train_ious'],
        'val_losses': history['val_losses'],
        'val_ious': history['val_ious'],
        'best_val_iou': max(history['val_ious']) if history['val_ious'] else 0
    }

    # 保存到文件
    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x)

    print(f"实验结果已保存到: {results_path}")

    return results, trainer, val_loader


def visualize_results(results, trainer, val_loader, config, experiment_name):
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
            train_ious=results['train_ious'],
            val_losses=results['val_losses'],
            val_ious=results['val_ious'],
            save_path=os.path.join(figures_dir, 'training_history.png'),
            show=False
        )

    # 计算混淆矩阵（需要预测）
    if viz_config.get('plot_confusion_matrix', True) and val_loader is not None:
        try:
            # 获取预测
            all_preds, all_targets = trainer.predict(val_loader)

            if all_preds is not None and all_targets is not None:
                # 导入指标计算
                from utils.metrics import calculate_confusion_matrix

                # 计算混淆矩阵
                cm = calculate_confusion_matrix(
                    all_preds, all_targets.squeeze(1),
                    num_classes=21
                )

                # 获取类别名称
                class_names = [
                    'background', 'aeroplane', 'bicycle', 'bird', 'boat',
                    'bottle', 'bus', 'car', 'cat', 'chair',
                    'cow', 'diningtable', 'dog', 'horse', 'motorbike',
                    'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
                ]

                fig = plot_confusion_matrix(
                    cm, class_names,
                    save_path=os.path.join(figures_dir, 'confusion_matrix.png'),
                    show=False
                )

                # 计算并保存指标
                from utils.metrics import calculate_miou, calculate_pixel_accuracy

                miou = calculate_miou(all_preds, all_targets.squeeze(1), num_classes=21)
                accuracy = calculate_pixel_accuracy(all_preds, all_targets.squeeze(1))

                metrics = {
                    'miou': float(miou),
                    'pixel_accuracy': float(accuracy),
                    'confusion_matrix': cm.tolist()
                }

                metrics_path = os.path.join(output_dir, 'metrics.json')
                with open(metrics_path, 'w') as f:
                    json.dump(metrics, f, indent=2)

                print(f"评估指标已保存到: {metrics_path}")
                print(f"mIoU: {miou:.4f}, 像素准确率: {accuracy:.4f}")

        except Exception as e:
            print(f"计算混淆矩阵失败: {e}")

    print(f"可视化结果已保存到: {figures_dir}")


def run_segmentation_experiment(config):
    """运行分割实验"""
    print("\n" + "="*60)
    print("图像分割实验")
    print("="*60)

    experiment_settings = config.get('experiment_settings', {})
    if not experiment_settings.get('run_segmentation_experiment', True):
        print("分割实验未启用")
        return

    segmentation_config = experiment_settings.get('segmentation_experiment', {})

    # 运行实验
    results, trainer, val_loader = run_experiment(
        config, 'segmentation', segmentation_config
    )

    if results is not None:
        visualize_results(results, trainer, val_loader, config, 'segmentation')

        print(f"\n分割实验完成!")
        print(f"最佳验证 IoU: {results['best_val_iou']:.4f}")
    else:
        print("\n分割实验失败!")


def run_classification_experiment(config):
    """运行分类实验（可选）"""
    print("\n" + "="*60)
    print("图像分类实验")
    print("="*60)

    experiment_settings = config.get('experiment_settings', {})
    if not experiment_settings.get('run_classification_experiment', False):
        print("分类实验未启用")
        return

    classification_config = experiment_settings.get('classification_experiment', {})

    print("分类实验需要额外实现（使用ResNet）")
    print("提示: 可以参考第一章的分类实验代码")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='运行图像分割实验')
    parser.add_argument('--config', type=str, default='configs/experiment.yaml',
                       help='配置文件路径')
    parser.add_argument('--experiment', type=str,
                       choices=['all', 'segmentation', 'classification', 'single'],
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
        run_segmentation_experiment(config)
        run_classification_experiment(config)
    elif args.experiment == 'segmentation':
        run_segmentation_experiment(config)
    elif args.experiment == 'classification':
        run_classification_experiment(config)
    elif args.experiment == 'single':
        if args.single_config:
            import json
            single_config = json.loads(args.single_config)
            experiment_name = single_config.get('name', 'single_experiment')
            results, trainer, val_loader = run_experiment(
                config, experiment_name, single_config
            )
            if results is not None:
                visualize_results(results, trainer, val_loader, config, experiment_name)
        else:
            print("单实验需要提供--single-config参数")

    print("\n" + "="*60)
    print("实验完成!")
    print("="*60)


if __name__ == "__main__":
    main()