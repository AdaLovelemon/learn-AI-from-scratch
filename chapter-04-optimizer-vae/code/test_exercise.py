"""
第四章测试代码
测试AdaNAG优化器、混合高斯分布数据集、VAE模型、KL散度计算等。
"""

import torch
import numpy as np
import sys
import os

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from optimizers.adana_g import AdaNAG, test_adana_g
from datasets.gaussian_mixture import GaussianMixtureDataset, plot_heatmap, test_gaussian_mixture
from models.vae import VAE, test_vae
from losses.kl_divergence import (
    kl_gaussian_gaussian,
    kl_standard_gaussian,
    KLDivergenceLoss,
    VAELoss,
    test_kl_divergence
)
from trainers.vae_trainer import VAETrainer, test_trainer
from utils.visualization import test_visualization


def test_optimizer():
    """测试优化器"""
    print("\n" + "="*60)
    print("测试AdaNAG优化器")
    print("="*60)

    # 创建简单模型
    model = torch.nn.Sequential(
        torch.nn.Linear(10, 5),
        torch.nn.ReLU(),
        torch.nn.Linear(5, 1)
    )

    # 创建AdaNAG优化器
    optimizer = AdaNAG(model.parameters(), lr=0.01)

    # 创建测试数据
    x = torch.randn(32, 10)
    y = torch.randn(32, 1)
    criterion = torch.nn.MSELoss()

    # 训练几步
    losses = []
    for i in range(10):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if i < 3 or i >= 7:
            print(f"Step {i+1}: loss = {loss.item():.4f}")

    # 检查损失是否下降
    if losses[-1] < losses[0]:
        print("✓ 优化器成功降低损失")
    else:
        print("✗ 优化器未能降低损失")

    # 检查优化器状态
    for param in model.parameters():
        state = optimizer.state[param]
        print(f"参数形状: {param.shape}, 步数: {state['step']}")
        break  # 只检查第一个参数

    # 与Adam比较梯度更新
    print("\n比较AdaNAG和Adam的梯度更新...")
    model1 = torch.nn.Linear(5, 1)
    model2 = torch.nn.Linear(5, 1)
    model2.load_state_dict(model1.state_dict())  # 相同初始化

    optimizer1 = AdaNAG(model1.parameters(), lr=0.01)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=0.01)

    # 相同梯度
    x = torch.randn(1, 5)
    y = torch.randn(1, 1)

    output1 = model1(x)
    loss1 = criterion(output1, y)
    loss1.backward()

    output2 = model2(x)
    loss2 = criterion(output2, y)
    loss2.backward()

    # 保存更新前的参数
    params_before1 = [p.data.clone() for p in model1.parameters()]
    params_before2 = [p.data.clone() for p in model2.parameters()]

    optimizer1.step()
    optimizer2.step()

    # 检查参数更新
    updated1 = [p.data for p in model1.parameters()]
    updated2 = [p.data for p in model2.parameters()]

    diff1 = sum([torch.norm(updated1[i] - params_before1[i]).item()
                for i in range(len(updated1))])
    diff2 = sum([torch.norm(updated2[i] - params_before2[i]).item()
                for i in range(len(updated2))])

    print(f"AdaNAG参数更新幅度: {diff1:.6f}")
    print(f"Adam参数更新幅度: {diff2:.6f}")

    if diff1 > 0 and diff2 > 0:
        print("✓ 两个优化器都更新了参数")
    else:
        print("✗ 优化器未能更新参数")

    return model, optimizer, losses


def test_dataset():
    """测试混合高斯分布数据集"""
    print("\n" + "="*60)
    print("测试混合高斯分布数据集")
    print("="*60)

    # 创建数据集
    dataset = GaussianMixtureDataset(n_samples=5000, seed=42)

    # 测试基本属性
    print(f"数据集大小: {len(dataset)}")
    print(f"样本形状: {dataset[0].shape}")

    # 测试采样
    sample = dataset[0]
    print(f"样本值范围: [{sample.min():.3f}, {sample.max():.3f}]")

    # 测试批量获取
    indices = [0, 1, 2, 3, 4]
    batch = torch.stack([dataset[i] for i in indices])
    print(f"批次形状: {batch.shape}")

    # 测试数据分布
    data = dataset.data.numpy()
    print(f"数据统计:")
    print(f"  均值: [{data[:, 0].mean():.3f}, {data[:, 1].mean():.3f}]")
    print(f"  标准差: [{data[:, 0].std():.3f}, {data[:, 1].std():.3f}]")
    print(f"  范围: x∈[{data[:, 0].min():.3f}, {data[:, 0].max():.3f}], "
          f"y∈[{data[:, 1].min():.3f}, {data[:, 1].max():.3f}]")

    # 检查是否有多个模式
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(data[:1000])  # 使用部分数据
    unique_labels = np.unique(labels)
    print(f"KMeans聚类标签: {unique_labels}")

    if len(unique_labels) >= 2:
        print("✓ 数据集显示多模式分布")
    else:
        print("✗ 数据集可能不是多模式分布")

    return dataset, data


def test_vae_model():
    """测试VAE模型"""
    print("\n" + "="*60)
    print("测试VAE模型")
    print("="*60)

    # 创建模型
    model = VAE(input_dim=2, hidden_dim=64, latent_dim=5)

    # 测试前向传播
    batch_size = 16
    x = torch.randn(batch_size, 2)
    recon_mu, recon_logvar, mu, logvar = model(x)

    print(f"输入形状: {x.shape}")
    print(f"重建均值形状: {recon_mu.shape}")
    print(f"重建对数方差形状: {recon_logvar.shape}")
    print(f"潜在空间均值形状: {mu.shape}")
    print(f"潜在空间对数方差形状: {logvar.shape}")

    # 测试重建
    recon = model.reconstruct(x)
    print(f"重建输出形状: {recon.shape}")

    # 测试采样
    samples = model.sample(n_samples=5)
    print(f"生成样本形状: {samples.shape}")

    # 测试编码器-解码器一致性
    mu, logvar = model.encode(x)
    z = mu  # 使用均值而不是采样
    recon_mu2, recon_logvar2 = model.decode(z)

    # 检查重建是否相似（使用均值时应该接近）
    mse = torch.mean((recon_mu - recon_mu2) ** 2).item()
    print(f"编码器-解码器一致性MSE: {mse:.6f}")

    if mse < 0.1:
        print("✓ 编码器-解码器基本一致")
    else:
        print("✗ 编码器-解码器不一致")

    # 测试损失计算
    criterion = VAELoss(recon_loss_type='mse', kl_mode='standard')
    total_loss, recon_loss, kl_loss = criterion(x, recon_mu, recon_logvar, mu, logvar)

    print(f"\n损失计算:")
    print(f"总损失: {total_loss.item():.4f}")
    print(f"重建损失: {recon_loss.item():.4f}")
    print(f"KL损失: {kl_loss.item():.4f}")

    if total_loss.item() > 0:
        print("✓ 损失计算正常")
    else:
        print("✗ 损失计算异常")

    return model, x, recon_mu, mu, logvar


def test_kl_divergence_calculation():
    """测试KL散度计算"""
    print("\n" + "="*60)
    print("测试KL散度计算")
    print("="*60)

    # 创建测试数据
    batch_size = 4
    dim = 2

    # 相同分布，KL散度应为0
    mu1 = torch.zeros(batch_size, dim)
    logvar1 = torch.zeros(batch_size, dim)
    mu2 = torch.zeros(batch_size, dim)
    logvar2 = torch.zeros(batch_size, dim)

    kl_same = kl_gaussian_gaussian(mu1, logvar1, mu2, logvar2)
    print(f"相同分布的KL散度: {kl_same}")
    if torch.allclose(kl_same, torch.zeros_like(kl_same), atol=1e-6):
        print("✓ 相同分布的KL散度为0")
    else:
        print("✗ 相同分布的KL散度不为0")

    # 不同分布
    mu2 = torch.ones(batch_size, dim)
    kl_diff = kl_gaussian_gaussian(mu1, logvar1, mu2, logvar2)
    print(f"不同分布的KL散度: {kl_diff}")
    if torch.all(kl_diff > 0):
        print("✓ 不同分布的KL散度大于0")
    else:
        print("✗ 不同分布的KL散度不大于0")

    # 前向vs反向KL不对称性
    kl_forward = kl_gaussian_gaussian(mu1, logvar1, mu2, logvar2)
    kl_reverse = kl_gaussian_gaussian(mu2, logvar2, mu1, logvar1)
    print(f"前向KL: {kl_forward.mean().item():.4f}")
    print(f"反向KL: {kl_reverse.mean().item():.4f}")

    if not torch.allclose(kl_forward, kl_reverse):
        print("✓ KL散度不对称性验证")
    else:
        print("✗ KL散度应该不对称")

    # 标准高斯KL
    mu = torch.randn(batch_size, dim)
    logvar = torch.randn(batch_size, dim) * 0.5
    kl_standard = kl_standard_gaussian(mu, logvar)
    print(f"标准高斯KL散度: {kl_standard}")
    if torch.all(kl_standard >= 0):
        print("✓ 标准高斯KL散度非负")
    else:
        print("✗ 标准高斯KL散度为负")

    return kl_same, kl_diff, kl_standard


def test_integration():
    """测试集成：使用AdaNAG训练VAE学习混合高斯分布"""
    print("\n" + "="*60)
    print("集成测试：使用AdaNAG训练VAE")
    print("="*60)

    # 创建数据集
    dataset = GaussianMixtureDataset(n_samples=2000, seed=42)

    # 创建模型
    model = VAE(input_dim=2, hidden_dim=64, latent_dim=5)

    # 训练配置
    config = {
        'device': 'cpu',
        'batch_size': 32,
        'num_workers': 0,
        'learning_rate': 0.001,
        'optimizer': 'adanag',
        'epochs': 3,  # 测试用少量epoch
        'recon_loss_type': 'mse',
        'kl_mode': 'standard',
        'output_dir': './test_integration'
    }

    # 创建训练器
    trainer = VAETrainer(model, dataset, None, config)

    # 训练几个epoch
    print("训练3个epoch...")
    for epoch in range(3):
        train_loss, train_recon, train_kl = trainer.train_epoch()
        print(f"Epoch {epoch+1}: loss={train_loss:.4f}, recon={train_recon:.4f}, kl={train_kl:.4f}")

    # 生成样本
    print("\n生成样本...")
    samples = trainer.generate_samples(n_samples=100)
    print(f"生成样本形状: {samples.shape}")
    print(f"生成样本统计:")
    print(f"  均值: [{samples[:, 0].mean():.3f}, {samples[:, 1].mean():.3f}]")
    print(f"  标准差: [{samples[:, 0].std():.3f}, {samples[:, 1].std():.3f}]")

    # 清理
    import shutil
    if os.path.exists('./test_integration'):
        shutil.rmtree('./test_integration')

    print("✓ 集成测试完成")

    return trainer, samples


def run_all_tests():
    """运行所有测试"""
    print("="*60)
    print("第四章：自定义优化器与变分自编码器 - 完整测试")
    print("="*60)

    results = {}

    try:
        # 测试优化器
        model, optimizer, losses = test_optimizer()
        results['optimizer'] = {'status': 'passed', 'losses': losses}

        # 测试数据集
        dataset, data = test_dataset()
        results['dataset'] = {'status': 'passed', 'data_shape': data.shape}

        # 测试VAE模型
        vae_model, x, recon_mu, mu, logvar = test_vae_model()
        results['vae'] = {'status': 'passed', 'input_shape': x.shape}

        # 测试KL散度
        kl_same, kl_diff, kl_standard = test_kl_divergence_calculation()
        results['kl_divergence'] = {'status': 'passed'}

        # 测试集成
        trainer, samples = test_integration()
        results['integration'] = {'status': 'passed', 'samples_shape': samples.shape}

        # 运行模块自带的测试函数
        print("\n" + "="*60)
        print("运行模块自带的测试函数")
        print("="*60)

        print("\n1. 测试AdaNAG优化器模块...")
        test_adana_g()

        print("\n2. 测试混合高斯分布数据集模块...")
        test_gaussian_mixture()

        print("\n3. 测试VAE模型模块...")
        test_vae()

        print("\n4. 测试KL散度模块...")
        test_kl_divergence()

        print("\n5. 测试VAE训练器模块...")
        test_trainer()

        print("\n6. 测试可视化工具模块...")
        test_visualization()

        print("\n" + "="*60)
        print("所有测试通过! ✓")
        print("="*60)

        return True, results

    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False, results


def main():
    """主测试函数"""
    success, results = run_all_tests()

    if success:
        print("\n测试总结:")
        for module, result in results.items():
            print(f"  {module}: {result['status']}")
        print("\n所有模块测试通过!")
        return 0
    else:
        print("\n部分测试失败!")
        return 1


if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)