"""
翻译数据集处理。
包含词汇表管理、数据加载和预处理功能。
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import re
from collections import Counter
from typing import List, Tuple, Dict, Optional


class Vocabulary:
    """词汇表管理"""

    def __init__(self, special_tokens=None):
        """
        参数:
            special_tokens: 特殊token列表，如['<pad>', '<sos>', '<eos>', '<unk>']
        """
        if special_tokens is None:
            special_tokens = ['<pad>', '<sos>', '<eos>', '<unk>']

        self.word2idx = {}
        self.idx2word = {}
        self.special_tokens = special_tokens

        # 添加特殊token
        for i, token in enumerate(special_tokens):
            self.word2idx[token] = i
            self.idx2word[i] = token

        self.next_idx = len(special_tokens)

    def add_word(self, word: str) -> int:
        """添加单词到词汇表"""
        if word not in self.word2idx:
            self.word2idx[word] = self.next_idx
            self.idx2word[self.next_idx] = word
            self.next_idx += 1
        return self.word2idx[word]

    def add_words(self, words: List[str]):
        """批量添加单词"""
        for word in words:
            self.add_word(word)

    def encode(self, text: str, max_len: Optional[int] = None,
               add_special_tokens: bool = True) -> List[int]:
        """将文本编码为token序列"""
        # 分词（简单空格分词）
        words = text.strip().split()

        # 转换为token ID
        tokens = []
        if add_special_tokens:
            tokens.append(self.word2idx['<sos>'])

        for word in words:
            token = self.word2idx.get(word, self.word2idx['<unk>'])
            tokens.append(token)

        if add_special_tokens:
            tokens.append(self.word2idx['<eos>'])

        # 截断或填充
        if max_len is not None:
            if len(tokens) > max_len:
                tokens = tokens[:max_len]
                # 确保以<eos>结尾
                if add_special_tokens:
                    tokens[-1] = self.word2idx['<eos>']
            else:
                # 填充
                pad_len = max_len - len(tokens)
                tokens.extend([self.word2idx['<pad>']] * pad_len)

        return tokens

    def decode(self, tokens: List[int], remove_special_tokens: bool = True) -> str:
        """将token序列解码为文本"""
        words = []
        for token in tokens:
            if token < len(self.idx2word):
                word = self.idx2word[token]
                if remove_special_tokens and word in self.special_tokens:
                    continue
                words.append(word)
            else:
                words.append('<unk>')

        return ' '.join(words)

    def __len__(self) -> int:
        return len(self.word2idx)

    def save(self, path: str):
        """保存词汇表"""
        import json
        data = {
            'word2idx': self.word2idx,
            'special_tokens': self.special_tokens,
            'next_idx': self.next_idx
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> 'Vocabulary':
        """加载词汇表"""
        import json
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        vocab = cls(special_tokens=data['special_tokens'])
        vocab.word2idx = {k: int(v) if isinstance(v, str) and v.isdigit() else v
                         for k, v in data['word2idx'].items()}
        vocab.idx2word = {int(k): v for k, v in vocab.word2idx.items()}
        vocab.next_idx = data['next_idx']

        return vocab


def build_vocabulary(texts: List[str], max_vocab_size: int = 50000,
                     min_freq: int = 1, special_tokens=None) -> Vocabulary:
    """从文本列表构建词汇表"""
    if special_tokens is None:
        special_tokens = ['<pad>', '<sos>', '<eos>', '<unk>']

    # 统计词频
    word_counts = Counter()
    for text in texts:
        words = text.strip().split()
        word_counts.update(words)

    # 过滤低频词
    if min_freq > 1:
        word_counts = {word: count for word, count in word_counts.items()
                      if count >= min_freq}

    # 按词频排序，取前max_vocab_size个
    sorted_words = sorted(word_counts.items(), key=lambda x: (-x[1], x[0]))
    if max_vocab_size > 0:
        sorted_words = sorted_words[:max_vocab_size - len(special_tokens)]

    # 创建词汇表
    vocab = Vocabulary(special_tokens)
    for word, _ in sorted_words:
        vocab.add_word(word)

    return vocab


class TranslationDataset(Dataset):
    """翻译数据集"""

    def __init__(self, src_texts: List[str], tgt_texts: List[str],
                 src_vocab: Vocabulary, tgt_vocab: Vocabulary,
                 max_seq_len: int = 100):
        """
        参数:
            src_texts: 源语言文本列表
            tgt_texts: 目标语言文本列表
            src_vocab: 源语言词汇表
            tgt_vocab: 目标语言词汇表
            max_seq_len: 最大序列长度
        """
        assert len(src_texts) == len(tgt_texts), "源语言和目标语言文本数量必须相同"

        self.src_texts = src_texts
        self.tgt_texts = tgt_texts
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_seq_len = max_seq_len

        # 预编码所有样本
        self.src_encoded = []
        self.tgt_encoded = []

        for src_text, tgt_text in zip(src_texts, tgt_texts):
            src_tokens = src_vocab.encode(src_text, max_len=max_seq_len)
            tgt_tokens = tgt_vocab.encode(tgt_text, max_len=max_seq_len)

            self.src_encoded.append(src_tokens)
            self.tgt_encoded.append(tgt_tokens)

    def __len__(self) -> int:
        return len(self.src_texts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        src_tensor = torch.tensor(self.src_encoded[idx], dtype=torch.long)
        tgt_tensor = torch.tensor(self.tgt_encoded[idx], dtype=torch.long)

        return src_tensor, tgt_tensor

    def get_text(self, idx: int, return_tensors: bool = False):
        """获取原始文本"""
        if return_tensors:
            return self[idx]
        else:
            return self.src_texts[idx], self.tgt_texts[idx]


def create_masks(src: torch.Tensor, tgt: torch.Tensor,
                 pad_token: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    创建注意力掩码

    参数:
        src: 源序列 [batch_size, src_len]
        tgt: 目标序列 [batch_size, tgt_len]
        pad_token: 填充token ID

    返回:
        src_mask: 源掩码 [batch_size, 1, 1, src_len]
        tgt_mask: 目标掩码 [batch_size, 1, tgt_len, tgt_len]
    """
    batch_size, src_len = src.shape
    _, tgt_len = tgt.shape

    # 源掩码：忽略填充token
    src_mask = (src != pad_token).unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, src_len]

    # 目标掩码：下三角掩码（用于自回归）且忽略填充token
    tgt_pad_mask = (tgt != pad_token).unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, tgt_len]
    tgt_sub_mask = torch.tril(torch.ones((tgt_len, tgt_len), dtype=torch.bool))
    tgt_mask = tgt_pad_mask & tgt_sub_mask.unsqueeze(0).unsqueeze(0)

    return src_mask, tgt_mask


def create_dummy_data(num_samples: int = 1000,
                      src_vocab_size: int = 100,
                      tgt_vocab_size: int = 100,
                      max_seq_len: int = 20) -> Tuple[List[str], List[str]]:
    """创建虚拟翻译数据（用于测试）"""
    src_texts = []
    tgt_texts = []

    for _ in range(num_samples):
        # 生成随机序列长度
        src_len = np.random.randint(5, max_seq_len)
        tgt_len = np.random.randint(5, max_seq_len)

        # 生成随机token序列
        src_tokens = [str(np.random.randint(1, src_vocab_size)) for _ in range(src_len)]
        tgt_tokens = [str(np.random.randint(1, tgt_vocab_size)) for _ in range(tgt_len)]

        src_texts.append(' '.join(src_tokens))
        tgt_texts.append(' '.join(tgt_tokens))

    return src_texts, tgt_texts


def load_wmt14_sample(data_dir: str = './data/wmt14',
                      split: str = 'train',
                      max_samples: int = 10000) -> Tuple[List[str], List[str]]:
    """
    加载WMT14 English-German数据集样本
    注意：需要先下载数据集
    """
    import os

    src_path = os.path.join(data_dir, f'{split}.en')
    tgt_path = os.path.join(data_dir, f'{split}.de')

    if not os.path.exists(src_path) or not os.path.exists(tgt_path):
        print(f"数据集文件不存在: {src_path} 或 {tgt_path}")
        print("请从 https://www.statmt.org/wmt14/translation-task.html 下载数据集")
        return [], []

    src_texts = []
    tgt_texts = []

    with open(src_path, 'r', encoding='utf-8') as f_src, \
         open(tgt_path, 'r', encoding='utf-8') as f_tgt:
        for i, (src_line, tgt_line) in enumerate(zip(f_src, f_tgt)):
            if i >= max_samples:
                break

            src_texts.append(src_line.strip())
            tgt_texts.append(tgt_line.strip())

    print(f"加载 {len(src_texts)} 个样本")
    return src_texts, tgt_texts


def create_translation_dataloader(src_texts: List[str], tgt_texts: List[str],
                                  src_vocab: Vocabulary, tgt_vocab: Vocabulary,
                                  batch_size: int = 32, max_seq_len: int = 100,
                                  shuffle: bool = True) -> DataLoader:
    """创建翻译数据加载器"""
    dataset = TranslationDataset(
        src_texts, tgt_texts, src_vocab, tgt_vocab, max_seq_len
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: tuple(zip(*batch))  # 保持原始格式，稍后处理
    )

    return dataloader


def test_translation_dataset():
    """测试翻译数据集模块"""
    print("=" * 60)
    print("测试翻译数据集")
    print("=" * 60)

    try:
        # 创建虚拟数据
        print("1. 创建虚拟数据...")
        src_texts, tgt_texts = create_dummy_data(num_samples=100)

        # 构建词汇表
        print("2. 构建词汇表...")
        src_vocab = build_vocabulary(src_texts, max_vocab_size=50)
        tgt_vocab = build_vocabulary(tgt_texts, max_vocab_size=50)

        print(f"源语言词汇表大小: {len(src_vocab)}")
        print(f"目标语言词汇表大小: {len(tgt_vocab)}")

        # 测试编码解码
        print("\n3. 测试编码解码...")
        test_text = "this is a test"
        encoded = src_vocab.encode(test_text, max_len=10)
        decoded = src_vocab.decode(encoded)

        print(f"原始文本: {test_text}")
        print(f"编码: {encoded}")
        print(f"解码: {decoded}")

        # 创建数据集
        print("\n4. 创建数据集...")
        dataset = TranslationDataset(src_texts, tgt_texts, src_vocab, tgt_vocab, max_seq_len=20)

        print(f"数据集大小: {len(dataset)}")

        # 获取一个样本
        src_tensor, tgt_tensor = dataset[0]
        print(f"源序列形状: {src_tensor.shape}")
        print(f"目标序列形状: {tgt_tensor.shape}")

        # 测试掩码创建
        print("\n5. 测试掩码创建...")
        src_batch = torch.stack([dataset[i][0] for i in range(4)])
        tgt_batch = torch.stack([dataset[i][1] for i in range(4)])

        src_mask, tgt_mask = create_masks(src_batch, tgt_batch)

        print(f"源掩码形状: {src_mask.shape}")
        print(f"目标掩码形状: {tgt_mask.shape}")

        # 测试数据加载器
        print("\n6. 测试数据加载器...")
        dataloader = create_translation_dataloader(
            src_texts, tgt_texts, src_vocab, tgt_vocab,
            batch_size=8, max_seq_len=20
        )

        for batch_idx, (src_batch, tgt_batch) in enumerate(dataloader):
            src_batch = torch.stack(src_batch)
            tgt_batch = torch.stack(tgt_batch)

            print(f"批次 {batch_idx}:")
            print(f"  源批次形状: {src_batch.shape}")
            print(f"  目标批次形状: {tgt_batch.shape}")

            if batch_idx >= 2:  # 只显示前3个批次
                break

        print("\n✓ 翻译数据集测试通过")
        return True

    except Exception as e:
        print(f"\n✗ 翻译数据集测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_translation_dataset()
    if success:
        print("\n翻译数据集模块测试完成!")
    else:
        print("\n翻译数据集模块测试失败!")