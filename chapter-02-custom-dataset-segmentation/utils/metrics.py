"""
分割任务评估指标。
包含mIoU、像素准确率等计算函数。
"""

import torch
import numpy as np


def calculate_iou(pred_mask, true_mask, num_classes, ignore_index=255):
    """
    计算每个类别的IoU

    参数:
        pred_mask: 预测的分割图 [H, W] 或 [B, H, W]
        true_mask: 真实的分割图 [H, W] 或 [B, H, W]
        num_classes: 类别数量（包括背景）
        ignore_index: 忽略的像素值

    返回:
        ious: 每个类别的IoU列表
    """
    # 确保是2D张量
    if pred_mask.dim() == 3:
        pred_mask = pred_mask.view(-1)
        true_mask = true_mask.view(-1)

    # 创建忽略掩码
    ignore_mask = (true_mask == ignore_index)

    # 移除忽略的像素
    pred_mask = pred_mask[~ignore_mask]
    true_mask = true_mask[~ignore_mask]

    ious = []

    for cls in range(num_classes):
        pred_cls = (pred_mask == cls)
        true_cls = (true_mask == cls)

        intersection = (pred_cls & true_cls).sum().float()
        union = (pred_cls | true_cls).sum().float()

        if union == 0:
            # 如果没有该类的真实样本，IoU设为NaN
            ious.append(float('nan'))
        else:
            ious.append((intersection / union).item())

    return ious


def calculate_miou(pred_mask, true_mask, num_classes, ignore_index=255):
    """
    计算平均IoU（mIoU）

    参数:
        pred_mask: 预测的分割图
        true_mask: 真实的分割图
        num_classes: 类别数量
        ignore_index: 忽略的像素值

    返回:
        miou: 平均IoU（忽略NaN值）
    """
    ious = calculate_iou(pred_mask, true_mask, num_classes, ignore_index)

    # 过滤NaN值
    valid_ious = [iou for iou in ious if not np.isnan(iou)]

    if len(valid_ious) == 0:
        return 0.0

    miou = np.mean(valid_ious)
    return miou


def calculate_pixel_accuracy(pred_mask, true_mask, ignore_index=255):
    """
    计算像素准确率

    参数:
        pred_mask: 预测的分割图
        true_mask: 真实的分割图
        ignore_index: 忽略的像素值

    返回:
        accuracy: 像素准确率
    """
    # 确保形状一致
    if pred_mask.shape != true_mask.shape:
        raise ValueError(f"形状不匹配: pred {pred_mask.shape}, true {true_mask.shape}")

    # 创建忽略掩码
    ignore_mask = (true_mask == ignore_index)

    # 计算正确预测的像素数量（忽略的像素除外）
    correct = (pred_mask == true_mask) & (~ignore_mask)
    total = (~ignore_mask).sum().float()

    if total == 0:
        return 0.0

    accuracy = correct.sum().float() / total
    return accuracy.item()


def calculate_confusion_matrix(pred_mask, true_mask, num_classes, ignore_index=255):
    """
    计算混淆矩阵

    参数:
        pred_mask: 预测的分割图 [H, W] 或 [B, H, W]
        true_mask: 真实的分割图 [H, W] 或 [B, H, W]
        num_classes: 类别数量
        ignore_index: 忽略的像素值

    返回:
        cm: 混淆矩阵 [num_classes, num_classes]
    """
    # 展平
    if pred_mask.dim() == 3:
        pred_mask = pred_mask.view(-1)
        true_mask = true_mask.view(-1)

    # 创建忽略掩码
    ignore_mask = (true_mask == ignore_index)

    # 移除忽略的像素
    pred_mask = pred_mask[~ignore_mask]
    true_mask = true_mask[~ignore_mask]

    # 初始化混淆矩阵
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)

    # 填充混淆矩阵
    for i in range(len(pred_mask)):
        cm[true_mask[i], pred_mask[i]] += 1

    return cm.numpy()


def calculate_per_class_metrics(pred_mask, true_mask, num_classes, ignore_index=255):
    """
    计算每个类别的精度、召回率和F1分数

    参数:
        pred_mask: 预测的分割图
        true_mask: 真实的分割图
        num_classes: 类别数量
        ignore_index: 忽略的像素值

    返回:
        metrics: 字典，包含每个类别的精度、召回率、F1分数
    """
    # 计算混淆矩阵
    cm = calculate_confusion_matrix(pred_mask, true_mask, num_classes, ignore_index)

    metrics = {
        'precision': [],
        'recall': [],
        'f1': []
    }

    for cls in range(num_classes):
        tp = cm[cls, cls]
        fp = cm[:, cls].sum() - tp
        fn = cm[cls, :].sum() - tp

        # 精度
        if tp + fp == 0:
            precision = float('nan')
        else:
            precision = tp / (tp + fp)

        # 召回率
        if tp + fn == 0:
            recall = float('nan')
        else:
            recall = tp / (tp + fn)

        # F1分数
        if precision + recall == 0 or np.isnan(precision) or np.isnan(recall):
            f1 = float('nan')
        else:
            f1 = 2 * precision * recall / (precision + recall)

        metrics['precision'].append(precision)
        metrics['recall'].append(recall)
        metrics['f1'].append(f1)

    return metrics


def batch_metrics(pred_masks, true_masks, num_classes, ignore_index=255):
    """
    批量计算指标

    参数:
        pred_masks: 预测的分割图列表或批次 [B, H, W]
        true_masks: 真实的分割图列表或批次 [B, H, W]
        num_classes: 类别数量
        ignore_index: 忽略的像素值

    返回:
        metrics: 平均指标字典
    """
    if isinstance(pred_masks, list):
        pred_masks = torch.stack(pred_masks)
        true_masks = torch.stack(true_masks)

    batch_size = pred_masks.shape[0]
    total_miou = 0.0
    total_accuracy = 0.0

    for i in range(batch_size):
        total_miou += calculate_miou(
            pred_masks[i], true_masks[i], num_classes, ignore_index
        )
        total_accuracy += calculate_pixel_accuracy(
            pred_masks[i], true_masks[i], ignore_index
        )

    avg_miou = total_miou / batch_size
    avg_accuracy = total_accuracy / batch_size

    # 计算总体混淆矩阵
    cm = calculate_confusion_matrix(
        pred_masks, true_masks, num_classes, ignore_index
    )

    # 计算总体指标
    overall_metrics = calculate_per_class_metrics(
        pred_masks, true_masks, num_classes, ignore_index
    )

    return {
        'miou': avg_miou,
        'pixel_accuracy': avg_accuracy,
        'confusion_matrix': cm,
        'per_class': overall_metrics
    }


def test_metrics():
    """测试指标计算函数"""
    print("=" * 60)
    print("测试分割指标")
    print("=" * 60)

    try:
        # 创建模拟数据
        batch_size = 2
        height, width = 10, 10
        num_classes = 3

        # 真实分割图
        true_mask = torch.randint(0, num_classes, (batch_size, height, width))

        # 预测分割图（模拟80%准确率）
        pred_mask = true_mask.clone()

        # 添加一些错误
        error_mask = torch.rand_like(pred_mask.float()) < 0.2
        pred_mask[error_mask] = torch.randint(0, num_classes, error_mask.sum().shape)

        print("1. 测试IoU计算...")
        for i in range(batch_size):
            ious = calculate_iou(pred_mask[i], true_mask[i], num_classes)
            miou = calculate_miou(pred_mask[i], true_mask[i], num_classes)

            print(f"  样本 {i}:")
            for cls, iou in enumerate(ious):
                print(f"    类别 {cls}: IoU = {iou:.3f}")
            print(f"    mIoU = {miou:.3f}")

        print("\n2. 测试像素准确率...")
        for i in range(batch_size):
            accuracy = calculate_pixel_accuracy(pred_mask[i], true_mask[i])
            print(f"  样本 {i}: 像素准确率 = {accuracy:.3f}")

        print("\n3. 测试混淆矩阵...")
        cm = calculate_confusion_matrix(pred_mask, true_mask, num_classes)
        print(f"  混淆矩阵形状: {cm.shape}")

        print("\n4. 测试批量指标...")
        metrics = batch_metrics(pred_mask, true_mask, num_classes)
        print(f"  批量 mIoU: {metrics['miou']:.3f}")
        print(f"  批量像素准确率: {metrics['pixel_accuracy']:.3f}")

        print("\n✓ 指标测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 指标测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_metrics()
    if success:
        print("\n分割指标测试完成!")
    else:
        print("\n分割指标测试失败!")