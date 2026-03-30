import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

# 导入之前定义好的 SimpleNet
from models.simplenet import SimpleNet

def train_and_test():
    # 指定设备 (GPU / CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'当前使用的设备: {device}')

    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 加载数据 (训练集、测试集)
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=True)

    # 实例化模型、损失函数、优化器并放到对应设备上
    model = SimpleNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    # 训练参数
    epochs = 5 # 默认 5 个 Epoch 可自行修改
    
    for epoch in range(epochs):
        model.train()
        total_num, correct_num = 0, 0
        running_loss = 0.0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            # 将数据和标签移至对应设备
            data, target = data.to(device), target.to(device)
            
            # 清空过去积累的梯度
            optimizer.zero_grad()
            
            # 前向传播、计算损失、反向传播并更新参数
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # 统计准确率与总数评估模型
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
        model.eval() # 切换到预测模式（不启用 Dropout 等训练特性的差异化行为）
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad(): # 测试过程无需梯度并可大幅节省内存与计算时间
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                
                output = model(data)
                test_loss += criterion(output, target).item()
                
                pred = output.argmax(dim=1)
                test_correct += (pred == target).sum().item()
                test_total += target.size(0)
                
        test_acc = test_correct / test_total
        avg_test_loss = test_loss / len(test_loader)
        print(f'=> Epoch {epoch+1} 测试结果，Test Loss: {avg_test_loss:.4f}, Test Accuracy: {test_acc:.4f}\n{"-"*40}')

    # 获取随机测试 batch 进行可视化预测对比
    visualize_batch(model, test_loader, device)


def visualize_batch(model, data_loader, device):
    """提取一个完整的 batch 并选取前 16 张图展示预测情况"""
    model.eval()
    dataiter = iter(data_loader)
    images, labels = next(dataiter)
    
    images_device = images.to(device)
    labels_device = labels.to(device)
    
    with torch.no_grad():
        outputs = model(images_device)
        preds = outputs.argmax(dim=1)
        
    # 转回 CPU 方便用 maplotlib 绘图
    images = images.cpu().numpy()
    preds = preds.cpu().numpy()
    labels = labels.cpu().numpy()
    
    # 限制绘制最多 16 张图像组成 4x4 的画布
    num_to_show = min(16, images.shape[0])
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    fig.subplots_adjust(hspace=0.4, wspace=0.4)
    
    for i, ax in enumerate(axes.flatten()):
        if i < num_to_show:
            img = images[i][0]                 # MNIST第一维是通道维直接取 0 即单通道
            img = img * 0.3081 + 0.1307        # 去掉标准化还原大致像素颜色有助于可视化
            ax.imshow(img, cmap='gray')
            
            true_label = labels[i]
            pred_label = preds[i]
            
            # 正确设为绿色，错误设为红色标题标注
            color = 'green' if true_label == pred_label else 'red'
            ax.set_title(f'T: {true_label}, P: {pred_label}', color=color)
            ax.axis('off')
        else:
            ax.axis('off')
            
    plt.suptitle("Model Predictions View on Random Mini-Batch", fontsize=16)
    plt.show()

if __name__ == '__main__':
    train_and_test()
