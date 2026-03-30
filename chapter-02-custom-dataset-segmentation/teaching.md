# 第二章：自己构建数据集与图像分割任务

## 本章目标
掌握处理真实世界非标准数据的能力，理解卷积的深层含义。

## 深度网络与残差
### 梯度消失问题
随着网络层数增加，梯度在反向传播过程中会逐渐变小，导致深层网络的参数难以更新，这种现象称为梯度消失。

### 残差连接（Residual Connection）
残差连接通过引入"跳跃连接"（skip connection）解决梯度消失问题。其核心思想是学习输入与输出之间的残差（差值），而不是直接学习目标映射。

#### 残差块结构
```
输入 x
↓
卷积层1 → 批归一化 → ReLU
↓
卷积层2 → 批归一化
↓
跳跃连接: x + 卷积输出
↓
ReLU
```

#### ResNet 与 LeNet-5 对比
- **LeNet-5**：5层网络，适合简单任务
- **ResNet**：可扩展到50+层，通过残差连接保持梯度流动
- **CIFAR-10 表现**：ResNet在CIFAR-10上能达到更高准确率（>90% vs LeNet-5的~70%）

### ResNet 代码示例
```python
import torch.nn as nn

class BasicBlock(nn.Module):
    """ResNet基础残差块"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 跳跃连接
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(identity)  # 跳跃连接
        out = self.relu(out)

        return out
```

## 自定义数据流
### torch.utils.data.Dataset
`Dataset` 是 PyTorch 中表示数据集的抽象类。自定义数据集需要实现两个方法：
- `__len__()`：返回数据集大小
- `__getitem__(idx)`：返回第 idx 个样本

### Caltech101 数据集示例
Caltech101 包含101个类别的物体图像，每个类别有40-800张图片。

#### 自定义 Dataset 实现
```python
import torch
from torch.utils.data import Dataset
from PIL import Image
import os

class Caltech101Dataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        # 遍历目录，收集样本
        for class_name in os.listdir(root_dir):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.endswith(('.jpg', '.png', '.jpeg')):
                        img_path = os.path.join(class_dir, img_name)
                        self.samples.append((img_path, class_name))

        # 创建类别到索引的映射
        self.classes = sorted(set([sample[1] for sample in self.samples]))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, class_name = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.class_to_idx[class_name]

        if self.transform:
            image = self.transform(image)

        return image, label
```

### 数据增强（Transforms）
数据增强通过对训练图像进行随机变换，增加数据多样性，提高模型泛化能力。

```python
from torchvision import transforms

# 训练集变换（包含数据增强）
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),      # 随机裁剪并调整大小
    transforms.RandomHorizontalFlip(),      # 随机水平翻转
    transforms.ColorJitter(0.2, 0.2, 0.2), # 颜色抖动
    transforms.ToTensor(),                  # 转换为张量
    transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet统计量
                         std=[0.229, 0.224, 0.225])
])

# 测试集变换（不包含随机增强）
test_transform = transforms.Compose([
    transforms.Resize(256),                 # 调整大小
    transforms.CenterCrop(224),             # 中心裁剪
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
```

## 工具对比：自定义 Dataset vs ImageFolder
### torchvision.datasets.ImageFolder
`ImageFolder` 是 PyTorch 提供的便捷工具，适用于按文件夹组织的图像数据集。

```python
from torchvision.datasets import ImageFolder

dataset = ImageFolder(root='path/to/data', transform=transform)
```

### 优缺点对比
| 特性 | 自定义 Dataset | ImageFolder |
|------|---------------|-------------|
| **灵活性** | 高，可处理任意数据格式 | 低，需特定目录结构 |
| **开发速度** | 慢，需要编写代码 | 快，一行代码 |
| **复杂逻辑** | 支持复杂数据预处理 | 仅支持简单加载 |
| **非图像数据** | 支持（文本、音频等） | 仅支持图像 |
| **标签自定义** | 完全自定义 | 从文件夹名派生 |

### 选择建议
- **简单图像分类**：使用 `ImageFolder`
- **复杂数据/非图像数据**：自定义 `Dataset`
- **需要特殊预处理**：自定义 `Dataset`

## 图像分割入门
### Pascal VOC 数据集
PASCAL Visual Object Classes (VOC) 是一个经典的图像分割数据集，包含：
- 20个物体类别
- 训练集：1464张图像
- 验证集：1449张图像
- 每张图像有像素级标注

#### 数据集结构
```
VOCdevkit/
├── VOC2012/
│   ├── Annotations/     # XML标注文件
│   ├── ImageSets/       # 分割文件列表
│   ├── JPEGImages/      # 原始图像
│   ├── SegmentationClass/  # 类别分割图
│   └── SegmentationObject/ # 实例分割图
```

#### 数据加载要点
1. **图像和标注对齐**：确保每个图像有对应的分割标注
2. **类别映射**：将类别名称映射为整数标签
3. **标注处理**：分割标注通常是PNG格式，每个像素值对应类别ID

## 分割模型：U-Net
### U-Net 结构特点
U-Net 是一种编码器-解码器结构的全卷积网络，专门设计用于医学图像分割，但同样适用于自然图像分割。

#### 网络结构
```
输入图像
↓
编码器（下采样）：提取特征，减小空间尺寸
↓
瓶颈层：深层特征表示
↓
解码器（上采样）：恢复空间尺寸，结合跳跃连接
↓
输出：分割图
```

#### 跳跃连接（Skip Connections）
U-Net的核心创新是将编码器的特征图与解码器的对应层连接，帮助解码器恢复空间细节。

### U-Net 优势
1. **全卷积**：可处理任意尺寸输入
2. **端到端**：直接输出分割图
3. **数据效率**：小数据集上表现良好
4. **多尺度特征**：结合不同层次的特征信息

## 评估指标：mIoU
### 交并比（Intersection over Union, IoU）
对于每个类别，IoU计算预测区域与真实区域的重叠程度：

```
IoU = (预测 ∩ 真实) / (预测 ∪ 真实)
```

### 平均交并比（mean IoU, mIoU）
对所有类别的IoU取平均值：

```
mIoU = (1/N) * Σ IoU_i
```

其中N为类别数（包括背景）。

### mIoU 计算示例
```python
def calculate_iou(pred_mask, true_mask, num_classes):
    """计算IoU"""
    ious = []

    for cls in range(num_classes):
        pred_cls = (pred_mask == cls)
        true_cls = (true_mask == cls)

        intersection = (pred_cls & true_cls).sum().float()
        union = (pred_cls | true_cls).sum().float()

        if union == 0:
            ious.append(float('nan'))  # 避免除以0
        else:
            ious.append((intersection / union).item())

    return ious
```

## 总结
本章介绍了深度残差网络、自定义数据集构建、数据增强技术、图像分割任务和U-Net模型。这些技能是处理真实世界计算机视觉问题的基础。