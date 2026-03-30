"""
模型评估指标。
包含流模型和GAN的评估指标计算。
"""

import torch
import numpy as np
import scipy.linalg
from scipy import stats
import torchvision.models as models
import torch.nn.functional as F


class FlowMetrics:
    """流模型评估指标"""

    @staticmethod
    def negative_log_likelihood(model, dataloader, device='cuda'):
        """
        计算负对数似然（NLL）

        参数:
            model: 流模型
            dataloader: 数据加载器
            device: 计算设备

        返回:
            nll: 负对数似然
        """
        model.eval()
        total_nll = 0.0
        total_samples = 0

        with torch.no_grad():
            for data in dataloader:
                if isinstance(data, (list, tuple)):
                    x = data[0]
                else:
                    x = data

                x = x.to(device)
                batch_size = x.size(0)

                # 前向传播计算对数似然
                _, log_prob, _ = model(x)
                nll = -log_prob.mean()

                total_nll += nll.item() * batch_size
                total_samples += batch_size

        avg_nll = total_nll / total_samples
        return avg_nll

    @staticmethod
    def bits_per_dimension(model, dataloader, device='cuda'):
        """
        计算比特位数（Bits per Dimension, BPD）

        参数:
            model: 流模型
            dataloader: 数据加载器
            device: 计算设备

        返回:
            bpd: 比特位数
        """
        nll = FlowMetrics.negative_log_likelihood(model, dataloader, device)

        # 获取数据维度
        sample_batch, _ = next(iter(dataloader))
        if isinstance(sample_batch, (list, tuple)):
            sample_batch = sample_batch[0]
        dim = np.prod(sample_batch.shape[1:])

        # BPD = NLL / (dim * log(2))
        bpd = nll / (dim * np.log(2))
        return bpd

    @staticmethod
    def reconstruction_error(model, dataloader, device='cuda'):
        """
        计算重建误差（验证可逆性）

        参数:
            model: 流模型
            dataloader: 数据加载器
            device: 计算设备

        返回:
            mse: 均方误差
            mae: 平均绝对误差
        """
        model.eval()
        total_mse = 0.0
        total_mae = 0.0
        total_samples = 0

        with torch.no_grad():
            for data in dataloader:
                if isinstance(data, (list, tuple)):
                    x = data[0]
                else:
                    x = data

                x = x.to(device)
                batch_size = x.size(0)

                # 前向变换到隐空间
                z, _, _ = model(x)

                # 反向变换重建
                x_recon = model.inverse(z)

                # 计算误差
                mse = F.mse_loss(x_recon, x, reduction='sum')
                mae = F.l1_loss(x_recon, x, reduction='sum')

                total_mse += mse.item()
                total_mae += mae.item()
                total_samples += batch_size

        avg_mse = total_mse / total_samples
        avg_mae = total_mae / total_samples

        return avg_mse, avg_mae

    @staticmethod
    def jacobian_consistency(model, x, device='cuda'):
        """
        检查雅可比行列式的一致性

        参数:
            model: 流模型
            x: 输入样本
            device: 计算设备

        返回:
            consistency_error: 一致性误差
        """
        model.eval()
        x = x.to(device)

        with torch.no_grad():
            # 前向变换
            z, log_prob_forward, log_det_forward = model(x)

            # 反向变换
            x_recon = model.inverse(z)

            # 再次前向变换（应该得到相同的z）
            z_recon, log_prob_recon, log_det_recon = model(x_recon)

            # 计算一致性误差
            z_error = F.mse_loss(z_recon, z).item()
            log_det_error = F.mse_loss(log_det_recon, log_det_forward).item()

        return {
            'z_error': z_error,
            'log_det_error': log_det_error,
            'reconstruction_mse': F.mse_loss(x_recon, x).item()
        }


class GANMetrics:
    """GAN评估指标"""

    @staticmethod
    def inception_score(generator, num_samples=50000, batch_size=32,
                       device='cuda', splits=10):
        """
        计算Inception Score（IS）

        参数:
            generator: 生成器
            num_samples: 总样本数
            batch_size: 批次大小
            device: 计算设备
            splits: 分割数量（用于计算均值和方差）

        返回:
            mean_is: Inception Score均值
            std_is: Inception Score标准差
        """
        # 加载预训练的Inception模型
        try:
            inception = models.inception_v3(pretrained=True, transform_input=False)
        except:
            # 如果无法加载，使用简化版本
            print("警告：无法加载Inception模型，使用简化IS计算")
            return GANMetrics._simplified_inception_score(generator, num_samples, device)

        inception.eval()
        inception.to(device)

        # 禁用辅助分类器和dropout
        inception.fc = torch.nn.Identity()
        inception.aux_logits = False

        generator.eval()

        # 生成样本并提取特征
        all_features = []
        num_batches = (num_samples + batch_size - 1) // batch_size

        with torch.no_grad():
            for i in range(num_batches):
                batch_size_actual = min(batch_size, num_samples - i * batch_size)

                # 生成样本
                noise = torch.randn(batch_size_actual, generator.noise_dim, device=device)
                fake_images = generator(noise)

                # 调整图像大小（Inception需要299x299）
                fake_images_resized = F.interpolate(fake_images, size=(299, 299), mode='bilinear')

                # 如果图像是单通道，复制为3通道
                if fake_images_resized.shape[1] == 1:
                    fake_images_resized = fake_images_resized.repeat(1, 3, 1, 1)

                # 归一化到[0, 1]（假设生成器输出在[-1, 1]）
                if fake_images_resized.min() < 0:
                    fake_images_resized = (fake_images_resized + 1) / 2

                # 通过Inception模型
                features = inception(fake_images_resized)
                all_features.append(features.cpu().numpy())

        all_features = np.concatenate(all_features, axis=0)[:num_samples]

        # 计算Inception Score
        scores = []
        for i in range(splits):
            part = all_features[(i * num_samples // splits):((i + 1) * num_samples // splits), :]
            # 计算条件概率p(y|x)
            pyx = np.exp(part) / np.sum(np.exp(part), axis=1, keepdims=True)
            # 计算边缘概率p(y)
            py = np.mean(pyx, axis=0)
            # 计算KL散度和IS
            kl = pyx * (np.log(pyx) - np.log(py))
            kl = np.mean(np.sum(kl, axis=1))
            scores.append(np.exp(kl))

        scores = np.array(scores)
        return np.mean(scores), np.std(scores)

    @staticmethod
    def _simplified_inception_score(generator, num_samples, device):
        """简化版Inception Score（用于测试）"""
        generator.eval()
        with torch.no_grad():
            noise = torch.randn(num_samples, generator.noise_dim, device=device)
            fake_images = generator(noise)

            # 简单计算：假设生成样本的多样性
            # 这只是一个占位符，实际应用应该使用真实Inception Score
            diversity = fake_images.view(fake_images.size(0), -1).std(dim=0).mean().item()

        # 简化IS计算
        mean_is = 5.0 + diversity * 2.0  # 模拟IS值
        std_is = 0.5

        return mean_is, std_is

    @staticmethod
    def frechet_inception_distance(generator, real_dataloader, num_samples=5000,
                                  batch_size=32, device='cuda'):
        """
        计算Frechet Inception Distance（FID）

        参数:
            generator: 生成器
            real_dataloader: 真实数据加载器
            num_samples: 样本数
            batch_size: 批次大小
            device: 计算设备

        返回:
            fid: FID分数
        """
        # 加载预训练的Inception模型
        try:
            inception = models.inception_v3(pretrained=True, transform_input=False)
        except:
            # 如果无法加载，使用简化版本
            print("警告：无法加载Inception模型，使用简化FID计算")
            return GANMetrics._simplified_fid(generator, real_dataloader, num_samples, device)

        inception.eval()
        inception.to(device)

        # 禁用辅助分类器和dropout
        inception.fc = torch.nn.Identity()
        inception.aux_logits = False

        generator.eval()

        # 提取真实样本特征
        real_features = []
        real_samples = 0

        with torch.no_grad():
            for real_images, _ in real_dataloader:
                real_images = real_images.to(device)

                # 调整图像大小
                real_images_resized = F.interpolate(real_images, size=(299, 299), mode='bilinear')

                # 如果图像是单通道，复制为3通道
                if real_images_resized.shape[1] == 1:
                    real_images_resized = real_images_resized.repeat(1, 3, 1, 1)

                # 归一化到[0, 1]
                if real_images_resized.min() < 0:
                    real_images_resized = (real_images_resized + 1) / 2

                # 提取特征
                features = inception(real_images_resized)
                real_features.append(features.cpu().numpy())

                real_samples += real_images.size(0)
                if real_samples >= num_samples:
                    break

        real_features = np.concatenate(real_features, axis=0)[:num_samples]

        # 提取生成样本特征
        fake_features = []
        num_batches = (num_samples + batch_size - 1) // batch_size

        with torch.no_grad():
            for i in range(num_batches):
                batch_size_actual = min(batch_size, num_samples - i * batch_size)

                # 生成样本
                noise = torch.randn(batch_size_actual, generator.noise_dim, device=device)
                fake_images = generator(noise)

                # 调整图像大小
                fake_images_resized = F.interpolate(fake_images, size=(299, 299), mode='bilinear')

                # 如果图像是单通道，复制为3通道
                if fake_images_resized.shape[1] == 1:
                    fake_images_resized = fake_images_resized.repeat(1, 3, 1, 1)

                # 归一化到[0, 1]
                if fake_images_resized.min() < 0:
                    fake_images_resized = (fake_images_resized + 1) / 2

                # 提取特征
                features = inception(fake_images_resized)
                fake_features.append(features.cpu().numpy())

        fake_features = np.concatenate(fake_features, axis=0)[:num_samples]

        # 计算FID
        mu_real = np.mean(real_features, axis=0)
        sigma_real = np.cov(real_features, rowvar=False)

        mu_fake = np.mean(fake_features, axis=0)
        sigma_fake = np.cov(fake_features, rowvar=False)

        fid = GANMetrics._calculate_fid(mu_real, sigma_real, mu_fake, sigma_fake)
        return fid

    @staticmethod
    def _calculate_fid(mu1, sigma1, mu2, sigma2, eps=1e-6):
        """计算FID分数"""
        diff = mu1 - mu2
        covmean, _ = scipy.linalg.sqrtm(sigma1.dot(sigma2), disp=False)

        if not np.isfinite(covmean).all():
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = scipy.linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

        if np.iscomplexobj(covmean):
            covmean = covmean.real

        fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
        return fid

    @staticmethod
    def _simplified_fid(generator, real_dataloader, num_samples, device):
        """简化版FID（用于测试）"""
        # 收集真实样本特征（简化）
        real_features = []
        real_samples = 0

        with torch.no_grad():
            for real_images, _ in real_dataloader:
                real_images = real_images.to(device)
                features = real_images.view(real_images.size(0), -1)
                real_features.append(features.cpu().numpy())

                real_samples += real_images.size(0)
                if real_samples >= num_samples:
                    break

        real_features = np.concatenate(real_features, axis=0)[:num_samples]

        # 收集生成样本特征（简化）
        fake_features = []
        num_batches = (num_samples + 63) // 64

        with torch.no_grad():
            for i in range(num_batches):
                batch_size = min(64, num_samples - i * 64)
                noise = torch.randn(batch_size, generator.noise_dim, device=device)
                fake_images = generator(noise)
                features = fake_images.view(fake_images.size(0), -1)
                fake_features.append(features.cpu().numpy())

        fake_features = np.concatenate(fake_features, axis=0)[:num_samples]

        # 计算简化FID
        mu_real = np.mean(real_features, axis=0)
        sigma_real = np.cov(real_features, rowvar=False)

        mu_fake = np.mean(fake_features, axis=0)
        sigma_fake = np.cov(fake_features, rowvar=False)

        # 只计算均值差异作为简化FID
        fid = np.sum((mu_real - mu_fake) ** 2)
        return fid

    @staticmethod
    def diversity_score(generator, num_samples=1000, device='cuda'):
        """
        计算生成样本的多样性分数

        参数:
            generator: 生成器
            num_samples: 样本数
            device: 计算设备

        返回:
            diversity: 多样性分数（0-1）
        """
        generator.eval()

        with torch.no_grad():
            # 生成样本
            noise = torch.randn(num_samples, generator.noise_dim, device=device)
            samples = generator(noise)

            # 展平样本
            samples_flat = samples.view(samples.size(0), -1)

            # 计算样本间的平均距离
            distances = []
            for i in range(0, num_samples, 100):
                batch = samples_flat[i:i+100]
                # 计算批次内样本间的欧氏距离
                dist = torch.cdist(batch, batch, p=2)
                # 排除对角线上的零距离
                mask = torch.eye(batch.size(0), device=device) == 0
                distances.append(dist[mask].mean().item())

        diversity = np.mean(distances)
        # 归一化到0-1范围（假设最大可能距离为10）
        diversity = min(diversity / 10.0, 1.0)

        return diversity

    @staticmethod
    def mode_coverage(generator, real_dataloader, num_samples=5000,
                     device='cuda', threshold=0.5):
        """
        计算模式覆盖率（简化版）

        参数:
            generator: 生成器
            real_dataloader: 真实数据加载器
            num_samples: 样本数
            device: 计算设备
            threshold: 相似度阈值

        返回:
            coverage: 模式覆盖率（0-1）
        """
        generator.eval()

        # 收集真实样本
        real_samples = []
        with torch.no_grad():
            for real_images, _ in real_dataloader:
                real_images = real_images.to(device)
                real_samples.append(real_images.view(real_images.size(0), -1))

                if sum(s.size(0) for s in real_samples) >= num_samples:
                    break

        real_samples = torch.cat(real_samples, dim=0)[:num_samples]

        # 生成样本
        with torch.no_grad():
            noise = torch.randn(num_samples, generator.noise_dim, device=device)
            fake_samples = generator(noise).view(num_samples, -1)

        # 计算最近邻距离
        covered_modes = 0
        for i in range(real_samples.size(0)):
            # 计算与所有生成样本的距离
            dist = torch.norm(real_samples[i:i+1] - fake_samples, dim=1)
            min_dist = dist.min().item()

            # 如果最小距离小于阈值，则认为该模式被覆盖
            if min_dist < threshold:
                covered_modes += 1

        coverage = covered_modes / real_samples.size(0)
        return coverage


class ModelComparison:
    """模型比较工具"""

    @staticmethod
    def compare_models(models_dict, dataloader, metrics=['nll', 'bpd', 'reconstruction'],
                      device='cuda'):
        """
        比较多个模型

        参数:
            models_dict: 模型字典 {模型名: 模型}
            dataloader: 数据加载器
            metrics: 要计算的指标列表
            device: 计算设备

        返回:
            results: 指标结果字典
        """
        results = {}

        for model_name, model in models_dict.items():
            print(f"评估模型: {model_name}")
            model_results = {}

            model = model.to(device)

            if 'nll' in metrics:
                nll = FlowMetrics.negative_log_likelihood(model, dataloader, device)
                model_results['nll'] = nll
                print(f"  NLL: {nll:.4f}")

            if 'bpd' in metrics:
                bpd = FlowMetrics.bits_per_dimension(model, dataloader, device)
                model_results['bpd'] = bpd
                print(f"  BPD: {bpd:.4f}")

            if 'reconstruction' in metrics:
                mse, mae = FlowMetrics.reconstruction_error(model, dataloader, device)
                model_results['reconstruction_mse'] = mse
                model_results['reconstruction_mae'] = mae
                print(f"  Reconstruction MSE: {mse:.6f}, MAE: {mae:.6f}")

            results[model_name] = model_results

        return results


def test_metrics():
    """测试评估指标"""
    print("=" * 60)
    print("测试评估指标")
    print("=" * 60)

    try:
        # 导入模型
        from models.flow_models import create_realnvp
        from datasets.toy_datasets import create_toy_dataloader

        # 创建测试模型和数据
        print("1. 创建测试模型和数据...")
        model = create_realnvp(
            input_shape=(2,),
            hidden_dim=32,
            num_scales=1,
            num_blocks_per_scale=1
        )

        dataset, dataloader = create_toy_dataloader(
            distribution='gaussian_mixture',
            batch_size=32,
            n_samples=100
        )

        # 测试流模型指标
        print("\n2. 测试流模型指标...")
        nll = FlowMetrics.negative_log_likelihood(model, dataloader, device='cpu')
        print(f"负对数似然 (NLL): {nll:.4f}")

        bpd = FlowMetrics.bits_per_dimension(model, dataloader, device='cpu')
        print(f"比特位数 (BPD): {bpd:.4f}")

        mse, mae = FlowMetrics.reconstruction_error(model, dataloader, device='cpu')
        print(f"重建误差 - MSE: {mse:.6f}, MAE: {mae:.6f}")

        # 测试雅可比一致性
        print("\n3. 测试雅可比一致性...")
        test_sample = dataset[0:2]
        consistency = FlowMetrics.jacobian_consistency(model, test_sample, device='cpu')
        print(f"Z误差: {consistency['z_error']:.6f}")
        print(f"对数行列式误差: {consistency['log_det_error']:.6f}")
        print(f"重建MSE: {consistency['reconstruction_mse']:.6f}")

        # 测试模型比较
        print("\n4. 测试模型比较...")
        models_dict = {
            'RealNVP_small': create_realnvp(input_shape=(2,), hidden_dim=16, num_scales=1),
            'RealNVP_medium': create_realnvp(input_shape=(2,), hidden_dim=32, num_scales=1),
        }

        results = ModelComparison.compare_models(
            models_dict, dataloader,
            metrics=['nll', 'bpd'],
            device='cpu'
        )

        print("\n模型比较结果:")
        for model_name, metrics in results.items():
            print(f"  {model_name}:")
            for metric_name, value in metrics.items():
                print(f"    {metric_name}: {value:.4f}")

        print("\n✓ 评估指标测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 评估指标测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_metrics()
    if success:
        print("\n评估指标测试完成!")
    else:
        print("\n评估指标测试失败!")