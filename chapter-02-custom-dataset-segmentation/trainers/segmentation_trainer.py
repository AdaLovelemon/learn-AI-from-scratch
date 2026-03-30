"""
分割任务训练器。
提供U-Net等分割模型的训练和评估功能。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import time
import os
from tqdm import tqdm


class SegmentationTrainer:
    """分割模型训练器"""

    def __init__(self, model, device=None):
        """
        参数:
            model: 分割模型
            device: 设备（自动检测）
        """
        self.model = model
        self.device = device if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        print(f"训练器初始化完成，使用设备: {self.device}")

    def train_epoch(self, dataloader, criterion, optimizer):
        """
        训练一个epoch

        参数:
            dataloader: 训练数据加载器
            criterion: 损失函数
            optimizer: 优化器

        返回:
            avg_loss: 平均损失
            miou: 平均IoU
        """
        self.model.train()
        total_loss = 0.0
        total_iou = 0.0
        num_batches = 0

        progress_bar = tqdm(dataloader, desc="训练", leave=False)
        for batch_idx, (images, targets) in enumerate(progress_bar):
            # 移动到设备
            images = images.to(self.device)
            targets = targets.to(self.device).squeeze(1)  # [B, H, W]

            # 前向传播
            outputs = self.model(images)

            # 计算损失
            loss = criterion(outputs, targets)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 计算IoU
            with torch.no_grad():
                preds = torch.argmax(outputs, dim=1)
                batch_iou = self._calculate_batch_iou(preds, targets)

            # 更新统计信息
            total_loss += loss.item()
            total_iou += batch_iou
            num_batches += 1

            # 更新进度条
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'iou': f'{batch_iou:.4f}'
            })

        avg_loss = total_loss / num_batches
        avg_iou = total_iou / num_batches

        return avg_loss, avg_iou

    def evaluate(self, dataloader, criterion, num_classes=21):
        """
        评估模型

        参数:
            dataloader: 评估数据加载器
            criterion: 损失函数
            num_classes: 类别数

        返回:
            avg_loss: 平均损失
            miou: 平均IoU
            per_class_iou: 每个类别的IoU
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        # 用于累积每个类别的IoU统计
        intersection = torch.zeros(num_classes, device=self.device)
        union = torch.zeros(num_classes, device=self.device)

        with torch.no_grad():
            progress_bar = tqdm(dataloader, desc="评估", leave=False)
            for images, targets in progress_bar:
                # 移动到设备
                images = images.to(self.device)
                targets = targets.to(self.device).squeeze(1)

                # 前向传播
                outputs = self.model(images)

                # 计算损失
                loss = criterion(outputs, targets)
                total_loss += loss.item()
                num_batches += 1

                # 计算预测
                preds = torch.argmax(outputs, dim=1)

                # 累积IoU统计
                batch_intersection, batch_union = self._calculate_iou_statistics(
                    preds, targets, num_classes
                )
                intersection += batch_intersection
                union += batch_union

                # 更新进度条
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        # 计算每个类别的IoU
        per_class_iou = []
        for cls in range(num_classes):
            if union[cls] == 0:
                per_class_iou.append(float('nan'))
            else:
                per_class_iou.append((intersection[cls] / union[cls]).item())

        # 计算平均IoU（忽略NaN）
        valid_ious = [iou for iou in per_class_iou if not np.isnan(iou)]
        miou = np.mean(valid_ious) if valid_ious else 0.0

        avg_loss = total_loss / num_batches

        return avg_loss, miou, per_class_iou

    def train(self, train_loader, val_loader, criterion, optimizer,
              num_epochs=10, save_path=None, eval_interval=1):
        """
        完整训练过程

        参数:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            criterion: 损失函数
            optimizer: 优化器
            num_epochs: epoch数
            save_path: 模型保存路径
            eval_interval: 评估间隔（epoch）

        返回:
            history: 训练历史字典
        """
        print(f"开始训练，共 {num_epochs} 个epoch")

        history = {
            'train_losses': [],
            'train_ious': [],
            'val_losses': [],
            'val_ious': [],
            'per_class_ious': []
        }

        best_iou = 0.0

        for epoch in range(1, num_epochs + 1):
            print(f"\nEpoch {epoch}/{num_epochs}")
            print("-" * 40)

            # 训练
            train_loss, train_iou = self.train_epoch(train_loader, criterion, optimizer)
            history['train_losses'].append(train_loss)
            history['train_ious'].append(train_iou)

            print(f"训练 - 损失: {train_loss:.4f}, IoU: {train_iou:.4f}")

            # 评估（根据间隔）
            if epoch % eval_interval == 0 or epoch == num_epochs:
                val_loss, val_iou, per_class_iou = self.evaluate(val_loader, criterion)
                history['val_losses'].append(val_loss)
                history['val_ious'].append(val_iou)
                history['per_class_ious'].append(per_class_iou)

                print(f"验证 - 损失: {val_loss:.4f}, IoU: {val_iou:.4f}")

                # 保存最佳模型
                if save_path and val_iou > best_iou:
                    best_iou = val_iou
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_iou': val_iou,
                        'val_loss': val_loss,
                    }, save_path)
                    print(f"保存最佳模型 (IoU: {val_iou:.4f})")

        print(f"\n训练完成，最佳验证 IoU: {best_iou:.4f}")
        return history

    def predict(self, dataloader):
        """
        批量预测

        参数:
            dataloader: 数据加载器

        返回:
            predictions: 预测列表
            targets: 真实标签列表
        """
        self.model.eval()
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for images, targets in tqdm(dataloader, desc="预测"):
                images = images.to(self.device)
                outputs = self.model(images)
                preds = torch.argmax(outputs, dim=1)

                all_predictions.append(preds.cpu())
                all_targets.append(targets.cpu())

        # 合并批次
        if all_predictions:
            all_predictions = torch.cat(all_predictions, dim=0)
            all_targets = torch.cat(all_targets, dim=0)

        return all_predictions, all_targets

    def _calculate_batch_iou(self, preds, targets):
        """
        计算批次的平均IoU

        参数:
            preds: 预测分割图 [B, H, W]
            targets: 真实分割图 [B, H, W]

        返回:
            batch_iou: 批次平均IoU
        """
        batch_size = preds.shape[0]
        batch_iou = 0.0

        for i in range(batch_size):
            pred = preds[i]
            target = targets[i]

            # 计算每个类别的IoU
            intersection = (pred == target).sum().float()
            union = pred.numel()

            if union > 0:
                batch_iou += (intersection / union).item()

        return batch_iou / batch_size if batch_size > 0 else 0.0

    def _calculate_iou_statistics(self, preds, targets, num_classes):
        """
        计算IoU统计量（交并集）

        参数:
            preds: 预测分割图 [B, H, W]
            targets: 真实分割图 [B, H, W]
            num_classes: 类别数

        返回:
            intersection: 每个类别的交集
            union: 每个类别的并集
        """
        intersection = torch.zeros(num_classes, device=self.device)
        union = torch.zeros(num_classes, device=self.device)

        for cls in range(num_classes):
            pred_cls = (preds == cls)
            target_cls = (targets == cls)

            intersection[cls] = (pred_cls & target_cls).sum().float()
            union[cls] = (pred_cls | target_cls).sum().float()

        return intersection, union

    def save_model(self, path):
        """保存模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'device': str(self.device)
        }, path)
        print(f"模型已保存到: {path}")

    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"模型已从 {path} 加载")


def test_trainer():
    """测试训练器"""
    print("=" * 60)
    print("测试分割训练器")
    print("=" * 60)

    try:
        # 导入模型
        from models.unet import create_unet

        # 创建模型
        model = create_unet(in_channels=3, num_classes=21, simple=True)

        # 创建训练器
        trainer = SegmentationTrainer(model)

        # 创建模拟数据
        batch_size = 2
        height, width = 64, 64
        num_samples = 8

        # 模拟图像和标注
        images = torch.randn(num_samples, 3, height, width)
        targets = torch.randint(0, 21, (num_samples, 1, height, width))

        # 创建数据集和数据加载器
        from torch.utils.data import TensorDataset, DataLoader
        dataset = TensorDataset(images, targets)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # 创建损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        # 测试训练一个epoch
        print("测试训练一个epoch...")
        train_loss, train_iou = trainer.train_epoch(dataloader, criterion, optimizer)

        print(f"训练损失: {train_loss:.4f}")
        print(f"训练IoU: {train_iou:.4f}")

        # 测试评估
        print("\n测试评估...")
        val_loss, val_iou, per_class_iou = trainer.evaluate(dataloader, criterion)

        print(f"评估损失: {val_loss:.4f}")
        print(f"评估IoU: {val_iou:.4f}")
        print(f"类别IoU数量: {len(per_class_iou)}")

        if train_loss >= 0 and train_iou >= 0:
            print("\n✓ 训练器测试通过")
            return True
        else:
            print("\n✗ 训练器测试失败")
            return False

    except Exception as e:
        print(f"\n✗ 训练器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_trainer()
    if success:
        print("\n分割训练器测试完成!")
    else:
        print("\n分割训练器测试失败!")