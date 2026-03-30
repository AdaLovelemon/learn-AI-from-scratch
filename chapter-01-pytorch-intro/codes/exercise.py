import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

# 导入提前定义好的 LeNet5
from models.lenet5 import LeNet5

# CIFAR-10 的类别标签
CLASSES = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

def train_and_test():
    best_acc = 0.0

    # 指定设备 (GPU / CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'当前使用的设备: {device}')

    # 数据预处理
    # CIFAR-10 常用的标准化参数为均值 (0.5, 0.5, 0.5) 和标准差 (0.5, 0.5, 0.5)
    transform = transforms.Compose([
        ...
    ])

    # 加载 CIFAR-10 数据 (训练集、测试集)
    train_dataset = datasets.CIFAR10(...)
    test_dataset = datasets.CIFAR10(...)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

    # 实例化模型、损失函数、优化器并放到对应设备上
    model = ...
    criterion = ...
    optimizer = ...

    # 训练参数
    epochs = 10     # CIFAR-10 相对复杂些，这里设置 10 个 Epoch (可自行调整)
    
    for epoch in range(epochs):
        model.train() # 切换为训练模式
        total_num, correct_num = 0, 0
        running_loss = 0.0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            # 将数据和标签移至对应设备 (GPU或CPU)
            data, target = data.to(device), target.to(device)
            
            # 清空过去积累的梯度
            ...
            
            # 前向传播、计算损失、反向传播并更新参数
            ...
            ...
            ...
            ...
            
            running_loss += loss.item()
            
            # 统计准确率与总数
            with torch.no_grad():
                total_num += target.size(0)
                pred = output.argmax(dim=1)
                correct_num += (pred == target).sum().item()
            
            # 实时打印每 200 个 batch 的平均损失
            if batch_idx % 200 == 199:
                print(f'Epoch [{epoch+1}/{epochs}], Step [{batch_idx+1}/{len(train_loader)}], '
                      f'Real-time Loss: {running_loss/200:.4f}')
                running_loss = 0.0

        # 计算并输出当前 Epoch 训练准确率
        train_acc = correct_num / total_num
        print(f'=> Epoch {epoch+1} 结束，Train Accuracy: {train_acc:.4f}')
        
        # ================= 测试模型 =================
        model.eval() # 切换到评估模式 (影响如 Dropout 的行为)
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad(): # 测试过程无需计算梯度以降低显存消耗、加快计算
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                
                ...
                test_loss += criterion(output, target).item()
                
                pred = output.argmax(dim=1)
                test_correct += (pred == target).sum().item()
                test_total += target.size(0)
                
        test_acc = test_correct / test_total
        best_acc = max(best_acc, test_acc)
        avg_test_loss = test_loss / len(test_loader)
        print(f'=> Epoch {epoch+1} 测试结果，Test Loss: {avg_test_loss:.4f}, Test Accuracy: {test_acc:.4f}\n{"-"*40}')

    # 获取随机测试 batch 进行可视化预测对比
    visualize_batch(model, test_loader, device)

    return best_acc

def visualize_batch(model, data_loader, device):
    """提取一个完整的 batch 并选取前 16 张图展示预测情况"""
    model.eval()
    dataiter = iter(data_loader)
    images, labels = next(dataiter)
    
    images_device = images.to(device)
    
    with torch.no_grad():
        outputs = model(images_device)
        preds = outputs.argmax(dim=1)
        
    # 转回 CPU 方便用 matplotlib 绘图
    images = images.cpu()
    preds = preds.cpu().numpy()
    labels = labels.numpy()
    
    # 限制绘制最多 16 张图像组成 4x4 的画布
    num_to_show = min(16, images.shape[0])
    fig, axes = plt.subplots(4, 4, figsize=(10, 11))
    fig.subplots_adjust(hspace=0.5, wspace=0.4)
    
    for i, ax in enumerate(axes.flatten()):
        if i < num_to_show:
            img = images[i]
            
            # 反归一化操作：x * std + mean -> x * 0.5 + 0.5
            img = img / 2 + 0.5
            npimg = img.numpy()
            
            # PyTorch 图像格式为 [C, H, W]，matplotlib 期望 [H, W, C]
            # 需要使用 transpose 转换一下维度
            ax.imshow(np.transpose(npimg, (1, 2, 0)))
            
            true_label = CLASSES[labels[i]]
            pred_label = CLASSES[preds[i]]
            
            # 预测正确设为绿色，错误设为红色标题标注
            color = 'green' if labels[i] == preds[i] else 'red'
            ax.set_title(f'T: {true_label}\nP: {pred_label}', color=color)
            ax.axis('off')
        else:
            ax.axis('off')
            
    plt.suptitle("LeNet-5 Predictions view on CIFAR-10", fontsize=16)
    plt.show()

if __name__ == '__main__':
    try:
        best_acc = train_and_test()
    except Exception as e:
        print(f"出现错误，是不是哪里写错了？错误信息: {e}")
        best_acc = 0

    if best_acc >= 0.61:
        print("通过练习，LeNet-5 模型在 CIFAR-10 上达到了不错的性能！")
    else:
        print("LeNet-5 模型在 CIFAR-10 上的性能不太理想，建议调整训练参数或增加训练轮数再试一次。")
