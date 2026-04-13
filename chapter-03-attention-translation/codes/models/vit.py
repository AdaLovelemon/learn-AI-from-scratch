"""
Vision Transformer (ViT) 模型。
包含图像块嵌入、位置编码和Transformer编码器。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .transformer import TransformerEncoderLayer, PositionalEncoding


class PatchEmbedding(nn.Module):
    """将图像分割为图像块并嵌入"""

    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        self.projection = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        # x: [batch_size, 3, img_size, img_size]
        x = self.projection(x)  # [batch_size, embed_dim, num_patches_h, num_patches_w]
        x = x.flatten(2)  # [batch_size, embed_dim, num_patches]
        x = x.transpose(1, 2)  # [batch_size, num_patches, embed_dim]
        return x


class VisionTransformer(nn.Module):
    """Vision Transformer模型"""

    def __init__(self, img_size=224, patch_size=16, in_channels=3,
                 num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()

        # 图像块嵌入
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # [CLS] token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        # Transformer编码器层
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(
                embed_dim,
                num_heads,
                int(embed_dim * mlp_ratio),
                dropout=dropout
            )
            for _ in range(depth)
        ])

        # 层归一化和分类头
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # 初始化
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重"""
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

        # 初始化图像块投影层
        nn.init.xavier_uniform_(self.patch_embed.projection.weight)
        if self.patch_embed.projection.bias is not None:
            nn.init.zeros_(self.patch_embed.projection.bias)

    def forward(self, x):
        batch_size = x.size(0)

        # 图像块嵌入
        x = self.patch_embed(x)  # [batch_size, num_patches, embed_dim]

        # 添加[CLS] token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # [batch_size, num_patches+1, embed_dim]

        # 添加位置编码
        x = x + self.pos_embed
        x = self.dropout(x)

        # Transformer编码器
        for layer in self.encoder_layers:
            x = layer(x)

        # 取[CLS] token用于分类
        x = self.norm(x)
        cls_output = x[:, 0]  # [batch_size, embed_dim]

        # 分类头
        output = self.head(cls_output)

        return output

    def extract_features(self, x):
        """提取中间特征"""
        batch_size = x.size(0)

        # 图像块嵌入
        x = self.patch_embed(x)

        # 添加[CLS] token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # 添加位置编码
        x = x + self.pos_embed
        x = self.dropout(x)

        # 存储各层特征
        features = []

        # Transformer编码器
        for layer in self.encoder_layers:
            x = layer(x)
            features.append(x)

        return features


class SimpleVisionTransformer(nn.Module):
    """简化的Vision Transformer（用于小数据集）"""

    def __init__(self, img_size=32, patch_size=8, in_channels=3,
                 num_classes=10, embed_dim=192, depth=4,
                 num_heads=4, mlp_ratio=4.0, dropout=0.1):
        super().__init__()

        # 图像块嵌入
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # [CLS] token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        # Transformer编码器层
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(
                embed_dim,
                num_heads,
                int(embed_dim * mlp_ratio),
                dropout=dropout
            )
            for _ in range(depth)
        ])

        # 层归一化和分类头
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # 初始化
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        batch_size = x.size(0)

        # 图像块嵌入
        x = self.patch_embed(x)

        # 添加[CLS] token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # 添加位置编码
        x = x + self.pos_embed
        x = self.dropout(x)

        # Transformer编码器
        for layer in self.encoder_layers:
            x = layer(x)

        # 取[CLS] token用于分类
        x = self.norm(x)
        cls_output = x[:, 0]

        # 分类头
        output = self.head(cls_output)

        return output


def create_vit(img_size=224, patch_size=16, in_channels=3, num_classes=1000,
               embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, dropout=0.1):
    """创建Vision Transformer模型"""
    return VisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=in_channels,
        num_classes=num_classes,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        dropout=dropout
    )


def create_simple_vit(img_size=32, patch_size=8, in_channels=3, num_classes=10,
                      embed_dim=192, depth=4, num_heads=4, mlp_ratio=4.0, dropout=0.1):
    """创建简化的Vision Transformer（适用于CIFAR-10等小数据集）"""
    return SimpleVisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=in_channels,
        num_classes=num_classes,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        dropout=dropout
    )


def test_vit():
    """测试Vision Transformer模块"""
    print("=" * 60)
    print("测试Vision Transformer模型")
    print("=" * 60)

    try:
        # 测试标准ViT
        print("1. 测试标准ViT...")
        vit = create_vit(
            img_size=224,
            patch_size=16,
            num_classes=1000,
            embed_dim=768,
            depth=12,
            num_heads=12
        )

        print(f"标准ViT参数量: {sum(p.numel() for p in vit.parameters()):,}")

        # 测试前向传播
        test_input = torch.randn(2, 3, 224, 224)
        output = vit(test_input)
        print(f"输入形状: {test_input.shape}")
        print(f"输出形状: {output.shape}")

        # 测试简化ViT
        print("\n2. 测试简化ViT（CIFAR-10尺寸）...")
        simple_vit = create_simple_vit(
            img_size=32,
            patch_size=8,
            num_classes=10,
            embed_dim=192,
            depth=4,
            num_heads=4
        )

        print(f"简化ViT参数量: {sum(p.numel() for p in simple_vit.parameters()):,}")

        # 测试前向传播
        test_input = torch.randn(4, 3, 32, 32)
        output = simple_vit(test_input)
        print(f"输入形状: {test_input.shape}")
        print(f"输出形状: {output.shape}")

        # 测试特征提取
        print("\n3. 测试特征提取...")
        features = vit.extract_features(test_input)
        print(f"特征层数: {len(features)}")
        for i, feat in enumerate(features):
            print(f"  层 {i+1} 形状: {feat.shape}")

        print("\n✓ Vision Transformer测试通过")
        return True

    except Exception as e:
        print(f"\n✗ Vision Transformer测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_vit()
    if success:
        print("\nViT模块测试完成!")
    else:
        print("\nViT模块测试失败!")