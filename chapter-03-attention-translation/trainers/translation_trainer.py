"""
翻译模型训练器。
支持Transformer模型的训练、评估和生成。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import time
import os
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional

from ..utils.metrics import calculate_bleu


class TranslationTrainer:
    """翻译模型训练器"""

    def __init__(self, model, device=None):
        """
        参数:
            model: 翻译模型（如Transformer）
            device: 设备（自动检测）
        """
        self.model = model
        self.device = device if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        print(f"训练器初始化完成，使用设备: {self.device}")

    def train_epoch(self, dataloader, criterion, optimizer, clip_grad=1.0):
        """
        训练一个epoch

        参数:
            dataloader: 训练数据加载器
            criterion: 损失函数
            optimizer: 优化器
            clip_grad: 梯度裁剪阈值

        返回:
            avg_loss: 平均损失
            avg_bleu: 平均BLEU分数（可选）
        """
        self.model.train()
        total_loss = 0.0
        total_bleu = 0.0
        num_batches = 0

        progress_bar = tqdm(dataloader, desc="训练", leave=False)
        for batch_idx, (src_batch, tgt_batch) in enumerate(progress_bar):
            # 转换为张量
            src = torch.stack(src_batch).to(self.device)
            tgt = torch.stack(tgt_batch).to(self.device)

            # 创建掩码
            from ..datasets.translation_dataset import create_masks
            src_mask, tgt_mask = create_masks(src, tgt[:, :-1])

            # 前向传播
            # 训练时使用教师强制：输入目标序列右移一位
            decoder_input = tgt[:, :-1]
            decoder_output = self.model(src, decoder_input, src_mask, tgt_mask)

            # 计算损失（忽略填充token）
            loss = criterion(
                decoder_output.reshape(-1, decoder_output.size(-1)),
                tgt[:, 1:].reshape(-1)
            )

            # 反向传播
            optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            if clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad)

            optimizer.step()

            # 计算BLEU分数（可选，可能较慢）
            with torch.no_grad():
                # 生成预测
                predictions = self._generate_batch(src, src_mask)
                batch_bleu = calculate_bleu(predictions, tgt[:, 1:])

            # 更新统计信息
            total_loss += loss.item()
            total_bleu += batch_bleu
            num_batches += 1

            # 更新进度条
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'bleu': f'{batch_bleu:.2f}'
            })

        avg_loss = total_loss / num_batches
        avg_bleu = total_bleu / num_batches

        return avg_loss, avg_bleu

    def evaluate(self, dataloader, criterion, max_gen_len=50):
        """
        评估模型

        参数:
            dataloader: 评估数据加载器
            criterion: 损失函数
            max_gen_len: 生成的最大长度

        返回:
            avg_loss: 平均损失
            avg_bleu: 平均BLEU分数
            generated_examples: 生成的示例
        """
        self.model.eval()
        total_loss = 0.0
        total_bleu = 0.0
        num_batches = 0
        generated_examples = []

        with torch.no_grad():
            progress_bar = tqdm(dataloader, desc="评估", leave=False)
            for src_batch, tgt_batch in progress_bar:
                src = torch.stack(src_batch).to(self.device)
                tgt = torch.stack(tgt_batch).to(self.device)

                # 创建掩码
                from ..datasets.translation_dataset import create_masks
                src_mask, _ = create_masks(src, tgt[:, :-1])

                # 计算损失（使用教师强制）
                decoder_input = tgt[:, :-1]
                decoder_output = self.model(src, decoder_input, src_mask)

                loss = criterion(
                    decoder_output.reshape(-1, decoder_output.size(-1)),
                    tgt[:, 1:].reshape(-1)
                )
                total_loss += loss.item()

                # 生成序列并计算BLEU
                predictions = self._generate_batch(src, src_mask, max_gen_len)
                batch_bleu = calculate_bleu(predictions, tgt[:, 1:])
                total_bleu += batch_bleu

                # 保存一些示例
                if len(generated_examples) < 5:
                    for i in range(min(3, src.size(0))):
                        generated_examples.append({
                            'src': src[i].cpu().numpy(),
                            'tgt': tgt[i].cpu().numpy(),
                            'pred': predictions[i].cpu().numpy()
                        })

                num_batches += 1
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'bleu': f'{batch_bleu:.2f}'
                })

        avg_loss = total_loss / num_batches
        avg_bleu = total_bleu / num_batches

        return avg_loss, avg_bleu, generated_examples

    def train(self, train_loader, val_loader, criterion, optimizer,
              num_epochs=10, save_path=None, eval_interval=1,
              clip_grad=1.0, patience=5):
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
            clip_grad: 梯度裁剪阈值
            patience: 早停耐心值

        返回:
            history: 训练历史字典
        """
        print(f"开始训练，共 {num_epochs} 个epoch")

        history = {
            'train_losses': [],
            'train_bleus': [],
            'val_losses': [],
            'val_bleus': [],
            'best_bleu': 0.0
        }

        best_bleu = 0.0
        patience_counter = 0

        for epoch in range(1, num_epochs + 1):
            print(f"\nEpoch {epoch}/{num_epochs}")
            print("-" * 40)

            # 训练
            train_loss, train_bleu = self.train_epoch(
                train_loader, criterion, optimizer, clip_grad
            )
            history['train_losses'].append(train_loss)
            history['train_bleus'].append(train_bleu)

            print(f"训练 - 损失: {train_loss:.4f}, BLEU: {train_bleu:.2f}")

            # 评估（根据间隔）
            if epoch % eval_interval == 0 or epoch == num_epochs:
                val_loss, val_bleu, examples = self.evaluate(val_loader, criterion)
                history['val_losses'].append(val_loss)
                history['val_bleus'].append(val_bleu)

                print(f"验证 - 损失: {val_loss:.4f}, BLEU: {val_bleu:.2f}")

                # 保存最佳模型
                if save_path and val_bleu > best_bleu:
                    best_bleu = val_bleu
                    history['best_bleu'] = best_bleu
                    self.save_model(save_path)
                    print(f"保存最佳模型 (BLEU: {val_bleu:.2f})")
                    patience_counter = 0
                else:
                    patience_counter += 1

                # 显示生成示例
                if examples:
                    print("\n生成示例:")
                    for i, example in enumerate(examples[:2]):
                        print(f"  示例 {i+1}:")
                        # 需要词汇表来解码，这里只显示ID
                        print(f"    源序列长度: {len(example['src'])}")
                        print(f"    目标序列长度: {len(example['tgt'])}")
                        print(f"    预测序列长度: {len(example['pred'])}")

                # 早停检查
                if patience_counter >= patience and patience > 0:
                    print(f"早停触发，{patience}个epoch未提升")
                    break

        print(f"\n训练完成，最佳验证 BLEU: {best_bleu:.2f}")
        return history

    def predict(self, src_sequences, src_vocab=None, tgt_vocab=None,
                max_len=50, batch_size=32):
        """
        批量预测

        参数:
            src_sequences: 源序列列表（文本或token）
            src_vocab: 源语言词汇表（如果输入是文本）
            tgt_vocab: 目标语言词汇表（用于解码输出）
            max_len: 生成的最大长度
            batch_size: 批大小

        返回:
            predictions: 预测列表（文本或token）
        """
        self.model.eval()

        # 处理输入
        if isinstance(src_sequences[0], str) and src_vocab is not None:
            # 文本输入，需要编码
            src_tokens = [src_vocab.encode(seq, max_len=100) for seq in src_sequences]
            src_tensor = torch.tensor(src_tokens, dtype=torch.long)
        else:
            # 已经是token
            src_tensor = torch.tensor(src_sequences, dtype=torch.long)

        # 分批处理
        all_predictions = []
        num_samples = src_tensor.size(0)

        with torch.no_grad():
            for i in range(0, num_samples, batch_size):
                batch_src = src_tensor[i:i+batch_size].to(self.device)

                # 创建源掩码
                from ..datasets.translation_dataset import create_masks
                src_mask, _ = create_masks(batch_src, batch_src)

                # 生成
                batch_preds = self._generate_batch(batch_src, src_mask, max_len)

                # 解码（如果有词汇表）
                if tgt_vocab is not None:
                    batch_texts = []
                    for pred in batch_preds:
                        text = tgt_vocab.decode(pred.cpu().numpy())
                        batch_texts.append(text)
                    all_predictions.extend(batch_texts)
                else:
                    all_predictions.extend(batch_preds)

        return all_predictions

    def _generate_batch(self, src, src_mask, max_len=50):
        """
        为批次生成序列

        参数:
            src: 源序列 [batch_size, src_len]
            src_mask: 源掩码
            max_len: 生成的最大长度

        返回:
            predictions: 预测序列 [batch_size, gen_len]
        """
        batch_size = src.size(0)
        device = src.device

        # 使用模型的generate方法
        if hasattr(self.model, 'generate'):
            return self.model.generate(src, src_mask, max_len=max_len)
        else:
            # 手动生成（贪心解码）
            start_token = 1  # <sos>
            end_token = 2    # <eos>

            # 编码源序列
            encoder_output = self.model.encode(src, src_mask)

            # 初始化目标序列
            tgt = torch.full((batch_size, 1), start_token, dtype=torch.long, device=device)

            for i in range(max_len - 1):
                # 创建目标掩码
                tgt_mask = torch.tril(torch.ones((i + 1, i + 1), device=device)).bool()
                tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0)

                # 解码
                decoder_output = self.model.decode(tgt, encoder_output, src_mask, tgt_mask)
                next_token_logits = self.model.output_layer(decoder_output[:, -1, :])
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

                # 添加到序列
                tgt = torch.cat([tgt, next_token], dim=1)

                # 检查是否所有序列都生成了结束token
                if (next_token == end_token).all():
                    break

            return tgt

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


def create_trainer(model, device=None):
    """创建训练器"""
    return TranslationTrainer(model, device)


def test_trainer():
    """测试训练器"""
    print("=" * 60)
    print("测试翻译训练器")
    print("=" * 60)

    try:
        # 导入模型和数据集
        from ..models.transformer import create_transformer
        from ..datasets.translation_dataset import (
            create_dummy_data, build_vocabulary, TranslationDataset
        )

        # 创建虚拟数据
        print("创建虚拟数据...")
        src_texts, tgt_texts = create_dummy_data(num_samples=100)

        # 构建词汇表
        src_vocab = build_vocabulary(src_texts, max_vocab_size=50)
        tgt_vocab = build_vocabulary(tgt_texts, max_vocab_size=50)

        # 创建数据集
        dataset = TranslationDataset(src_texts, tgt_texts, src_vocab, tgt_vocab, max_seq_len=20)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

        # 创建模型
        print("创建模型...")
        model = create_transformer(
            src_vocab_size=len(src_vocab),
            tgt_vocab_size=len(tgt_vocab),
            d_model=64,
            num_heads=4,
            num_encoder_layers=2,
            num_decoder_layers=2
        )

        # 创建训练器
        trainer = TranslationTrainer(model)

        # 创建损失函数和优化器
        criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略填充token
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        # 测试训练一个epoch
        print("\n测试训练一个epoch...")
        train_loss, train_bleu = trainer.train_epoch(dataloader, criterion, optimizer)

        print(f"训练损失: {train_loss:.4f}")
        print(f"训练BLEU: {train_bleu:.2f}")

        # 测试评估
        print("\n测试评估...")
        val_loss, val_bleu, examples = trainer.evaluate(dataloader, criterion)

        print(f"评估损失: {val_loss:.4f}")
        print(f"评估BLEU: {val_bleu:.2f}")
        print(f"示例数量: {len(examples)}")

        # 测试预测
        print("\n测试预测...")
        src_sample = src_texts[:3]
        predictions = trainer.predict(src_sample, src_vocab, tgt_vocab, max_len=15)

        print(f"源序列数量: {len(src_sample)}")
        print(f"预测数量: {len(predictions)}")
        for i, (src, pred) in enumerate(zip(src_sample[:2], predictions[:2])):
            print(f"  示例 {i+1}:")
            print(f"    源: {src[:50]}...")
            print(f"    预测: {pred[:50]}...")

        if train_loss >= 0 and val_loss >= 0:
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
        print("\n翻译训练器测试完成!")
    else:
        print("\n翻译训练器测试失败!")