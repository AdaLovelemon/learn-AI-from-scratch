"""
ResNet模型实现。
包含基础残差块和简化版ResNet，适用于图像分类任务。
"""

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """ResNet基础残差块"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        # 跳跃连接
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels * self.expansion,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels * self.expansion)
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


class SimpleResNet(nn.Module):
    """简化的ResNet模型，适用于CIFAR-10等小尺寸图像分类"""

    def __init__(self, block, num_blocks, num_classes=10):
        super(SimpleResNet, self).__init__()
        self.in_channels = 64

        # 初始卷积层
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # 残差块层
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # 分类头
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []

        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


def create_resnet18(num_classes=10):
    """创建ResNet-18模型"""
    return SimpleResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)


def create_resnet34(num_classes=10):
    """创建ResNet-34模型"""
    return SimpleResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes)


def test_resnet():
    """测试ResNet模型"""
    print("=" * 60)
    print("测试ResNet模型")
    print("=" * 60)

    # 测试ResNet-18
    model = create_resnet18(num_classes=10)

    print(f"模型类型: ResNet-18")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 测试前向传播
    test_input = torch.randn(4, 3, 32, 32)  # batch_size=4, CIFAR-10尺寸
    output = model(test_input)

    print(f"输入形状: {test_input.shape}")
    print(f"输出形状: {output.shape}")

    if output.shape == (4, 10):
        print("✓ 前向传播测试通过")
        return True
    else:
        print("✗ 前向传播测试失败")
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_resnet()
    if success:
        print("\nResNet测试完成!")
    else:
        print("\nResNet测试失败!")