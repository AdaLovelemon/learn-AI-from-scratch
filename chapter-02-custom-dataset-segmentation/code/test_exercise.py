"""
第二章练习测试代码
用于验证Pascal VOC数据集加载和U-Net分割模型
"""

import torch
import torch.nn as nn
import os
import sys
import numpy as np

# 添加当前目录到路径，以便导入exercise_starter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_dataset_structure():
    """测试数据集类的基本结构"""
    print("=" * 60)
    print("测试1: 数据集类结构测试")
    print("=" * 60)

    try:
        from exercise_starter import VOCDataset

        # 检查类属性
        print(f"类别数量: {len(VOCDataset.CLASSES)} (期望: 21)")
        print(f"类别列表: {VOCDataset.CLASSES[:5]}...")

        if len(VOCDataset.CLASSES) == 21:
            print("✓ 类别数量正确")
        else:
            print("✗ 类别数量错误")
            return False

        # 测试类方法是否存在
        required_methods = ['__init__', '__len__', '__getitem__']
        for method in required_methods:
            if hasattr(VOCDataset, method):
                print(f"✓ 方法 {method} 存在")
            else:
                print(f"✗ 方法 {method} 缺失")
                return False

        print("\n✓ 数据集类结构测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 数据集类结构测试失败: {e}")
        return False

def test_unet_structure():
    """测试U-Net模型结构"""
    print("\n" + "=" * 60)
    print("测试2: U-Net模型结构测试")
    print("=" * 60)

    try:
        from exercise_starter import UNet

        # 创建模型
        model = UNet(in_channels=3, num_classes=21)

        # 检查参数量
        total_params = sum(p.numel() for p in model.parameters())
        print(f"模型总参数量: {total_params:,}")
        print(f"模型结构: {model}")

        # 检查必要的模块
        required_modules = ['enc1', 'enc2', 'enc3', 'enc4', 'bottleneck', 'dec1', 'dec2', 'dec3', 'dec4']
        for module_name in required_modules:
            if hasattr(model, module_name):
                print(f"✓ 模块 {module_name} 存在")
            else:
                print(f"✗ 模块 {module_name} 缺失")
                return False

        # 测试前向传播（使用小尺寸输入以减少内存）
        test_input = torch.randn(2, 3, 64, 64)  # 小尺寸测试
        try:
            output = model(test_input)
            expected_shape = (2, 21, 64, 64)  # batch_size=2, num_classes=21, 64x64

            if output.shape == expected_shape:
                print(f"\n✓ 前向传播测试通过")
                print(f"  输入形状: {test_input.shape}")
                print(f"  输出形状: {output.shape} (期望: {expected_shape})")
                return True
            else:
                print(f"\n✗ 前向传播测试失败")
                print(f"  输入形状: {test_input.shape}")
                print(f"  输出形状: {output.shape} (期望: {expected_shape})")
                return False

        except Exception as e:
            print(f"\n✗ 前向传播执行失败: {e}")
            return False

    except Exception as e:
        print(f"\n✗ U-Net模型测试失败: {e}")
        return False

def test_iou_calculation():
    """测试IoU计算函数"""
    print("\n" + "=" * 60)
    print("测试3: IoU计算测试")
    print("=" * 60)

    try:
        from exercise_starter import calculate_iou

        # 创建测试数据
        batch_size = 2
        height, width = 10, 10
        num_classes = 3

        # 情况1: 完美预测
        true_mask1 = torch.randint(0, num_classes, (height, width))
        pred_mask1 = true_mask1.clone()
        ious1 = calculate_iou(pred_mask1, true_mask1, num_classes)

        print("情况1 - 完美预测:")
        for cls, iou in enumerate(ious1):
            print(f"  类别 {cls}: IoU = {iou:.3f} (期望: 1.000)")

        # 检查是否所有IoU都接近1.0
        if all(abs(iou - 1.0) < 0.01 for iou in ious1 if not np.isnan(iou)):
            print("✓ 完美预测测试通过")
        else:
            print("✗ 完美预测测试失败")
            return False

        # 情况2: 随机预测
        true_mask2 = torch.randint(0, num_classes, (height, width))
        pred_mask2 = torch.randint(0, num_classes, (height, width))
        ious2 = calculate_iou(pred_mask2, true_mask2, num_classes)

        print("\n情况2 - 随机预测:")
        for cls, iou in enumerate(ious2):
            if not np.isnan(iou):
                print(f"  类别 {cls}: IoU = {iou:.3f}")

        # 检查IoU值在合理范围内 [0, 1]
        valid_ious = [iou for iou in ious2 if not np.isnan(iou)]
        if all(0 <= iou <= 1 for iou in valid_ious):
            print("✓ IoU范围测试通过")
        else:
            print("✗ IoU范围测试失败")
            return False

        # 情况3: 忽略索引测试
        ignore_index = 255
        true_mask3 = torch.randint(0, num_classes, (height, width))
        true_mask3[0, 0] = ignore_index  # 设置一个忽略像素
        pred_mask3 = true_mask3.clone()
        ious3 = calculate_iou(pred_mask3, true_mask3, num_classes, ignore_index)

        print("\n情况3 - 忽略索引测试:")
        print(f"  忽略像素数量: {(true_mask3 == ignore_index).sum().item()}")
        print("  IoU计算应排除忽略像素")

        print("\n✓ IoU计算测试通过")
        return True

    except Exception as e:
        print(f"\n✗ IoU计算测试失败: {e}")
        return False

def test_training_functions():
    """测试训练和评估函数结构"""
    print("\n" + "=" * 60)
    print("测试4: 训练函数结构测试")
    print("=" * 60)

    try:
        from exercise_starter import train_epoch, evaluate

        # 检查函数是否存在
        required_functions = ['train_epoch', 'evaluate']
        for func_name in required_functions:
            if func_name in globals() or func_name in locals():
                print(f"✓ 函数 {func_name} 存在")
            else:
                print(f"✗ 函数 {func_name} 缺失")
                return False

        # 创建模拟数据
        batch_size = 2
        num_classes = 21

        # 模拟模型
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, num_classes, kernel_size=3, padding=1)

            def forward(self, x):
                return self.conv(x)

        # 模拟数据加载器
        class MockDataLoader:
            def __init__(self):
                self.data = [
                    (torch.randn(batch_size, 3, 64, 64),
                     torch.randint(0, num_classes, (batch_size, 64, 64)))
                ]

            def __iter__(self):
                return iter(self.data)

            def __len__(self):
                return 1

        # 测试函数调用（不实际训练）
        print("测试函数调用...")

        model = MockModel()
        dataloader = MockDataLoader()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters())
        device = torch.device('cpu')

        try:
            # 测试train_epoch函数结构
            loss, miou = train_epoch(model, dataloader, criterion, optimizer, device)
            print(f"train_epoch返回: loss={loss:.4f}, miou={miou:.4f}")

            # 测试evaluate函数结构
            eval_loss, eval_miou, per_class_iou = evaluate(
                model, dataloader, criterion, device, num_classes
            )
            print(f"evaluate返回: loss={eval_loss:.4f}, miou={eval_miou:.4f}")
            print(f"每类IoU数量: {len(per_class_iou)} (期望: {num_classes})")

            print("\n✓ 训练函数结构测试通过")
            return True

        except Exception as e:
            print(f"\n✗ 训练函数执行测试失败: {e}")
            print("注意: 函数可能尚未完全实现")
            return False

    except Exception as e:
        print(f"\n✗ 训练函数结构测试失败: {e}")
        return False

def test_data_transforms():
    """测试数据变换函数"""
    print("\n" + "=" * 60)
    print("测试5: 数据变换测试")
    print("=" * 60)

    try:
        from exercise_starter import get_transforms

        # 测试训练变换
        train_transform, train_target_transform = get_transforms('train', image_size=256)
        print("训练变换:")
        print(f"  图像变换: {train_transform}")
        print(f"  标注变换: {train_target_transform}")

        # 测试验证变换
        val_transform, val_target_transform = get_transforms('val', image_size=256)
        print("\n验证变换:")
        print(f"  图像变换: {val_transform}")
        print(f"  标注变换: {val_target_transform}")

        # 检查变换是否为Compose对象
        from torchvision import transforms
        if isinstance(train_transform, transforms.Compose):
            print("✓ 训练图像变换类型正确")
        else:
            print("✗ 训练图像变换类型错误")
            return False

        if isinstance(val_transform, transforms.Compose):
            print("✓ 验证图像变换类型正确")
        else:
            print("✗ 验证图像变换类型错误")
            return False

        print("\n✓ 数据变换测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 数据变换测试失败: {e}")
        return False

def run_all_tests():
    """运行所有测试"""
    print("开始运行第二章练习测试...")
    print()

    results = []

    # 运行测试
    results.append(("数据集结构测试", test_dataset_structure()))
    results.append(("U-Net模型测试", test_unet_structure()))
    results.append(("IoU计算测试", test_iou_calculation()))
    results.append(("训练函数测试", test_training_functions()))
    results.append(("数据变换测试", test_data_transforms()))

    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)

    passed = 0
    total = len(results)

    for test_name, success in results:
        status = "✓ 通过" if success else "✗ 失败"
        print(f"{test_name}: {status}")
        if success:
            passed += 1

    print(f"\n通过 {passed}/{total} 个测试")

    if passed == total:
        print("\n🎉 所有测试通过！")
        print("提示: 你可以尝试训练完整的模型并在真实数据上测试")
        return True
    else:
        print("\n⚠️ 部分测试失败")
        print("请检查你的实现，确保所有TODO部分都已完成")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)