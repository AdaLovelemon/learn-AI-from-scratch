import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset
import random
import argparse
import os

from dataset.wiki import WikiDataset
from dataset.news import NewsDataset
from dataset.mixed import MixedCorpusDataset

from models.bert import BERT
# 使用 HuggingFace 的 AutoTokenizer
from transformers import AutoTokenizer

class BERTPretrainDataset(IterableDataset):
    """
    针对 BERT 预训练的数据包装器，支持 MLM 和 NSP 任务。
    """
    def __init__(self, corpus_dataset, tokenizer, max_len=128, mlm_prob=0.15):
        super().__init__()
        self.corpus = corpus_dataset
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mlm_prob = mlm_prob
        self.vocab = tokenizer.get_vocab()
        self.vocab_list = list(self.vocab.keys())

    def _mask_tokens(self, tokens):
        """实现 MLM 的掩码策略"""
        input_ids = []
        labels = []
        
        for token_id in tokens:
            prob = random.random()
            if prob < self.mlm_prob:
                prob /= self.mlm_prob
                
                # 80% 替换为 [MASK]
                if prob < 0.8:
                    input_ids.append(self.tokenizer.mask_token_id)
                # 10% 替换为随机词
                elif prob < 0.9:
                    input_ids.append(random.choice(range(len(self.vocab))))
                # 10% 保持不变
                else:
                    input_ids.append(token_id)
                
                labels.append(token_id)
            else:
                input_ids.append(token_id)
                labels.append(-100) # 忽略计算损失
        return input_ids, labels

    def __iter__(self):
        # 简单实现：将语料库中的长文本切分为两半来构造 NSP 样本
        # 在真实场景中，通常需要跨句子构造
        for text in self.corpus:
            lines = [l for l in text.split('\n') if len(l.strip()) > 5]
            if len(lines) < 2:
                continue
            
            # 50% 概率构造正样本 (IsNext)，50% 概率构造负样本 (NotNext)
            is_next = random.random() > 0.5
            
            if is_next:
                # 正样本：取相邻的两行
                idx = random.randint(0, len(lines) - 2)
                sent_a, sent_b = lines[idx], lines[idx+1]
                label_nsp = 1
            else:
                # 负样本：取不相邻的两行或者随机采样（此处简化为取两行不相邻的）
                idx_a = random.randint(0, len(lines) - 1)
                idx_b = random.randint(0, len(lines) - 1)
                while idx_a == idx_b:
                    idx_b = random.randint(0, len(lines) - 1)
                sent_a, sent_b = lines[idx_a], lines[idx_b]
                label_nsp = 0

            # 编码流程
            encoding_a = self.tokenizer.encode(sent_a, add_special_tokens=False)
            encoding_b = self.tokenizer.encode(sent_b, add_special_tokens=False)
            
            # 裁剪长度以适应 [CLS] A [SEP] B [SEP]
            max_num_tokens = self.max_len - 3
            while len(encoding_a) + len(encoding_b) > max_num_tokens:
                if len(encoding_a) > len(encoding_b):
                    encoding_a.pop()
                else:
                    encoding_b.pop()
            
            # 构造 MLM labels 和 input_ids
            input_a, labels_a = self._mask_tokens(encoding_a)
            input_b, labels_b = self._mask_tokens(encoding_b)
            
            # 拼接
            input_ids = [self.tokenizer.cls_token_id] + input_a + [self.tokenizer.sep_token_id] + input_b + [self.tokenizer.sep_token_id]
            token_type_ids = [0] * (len(input_a) + 2) + [1] * (len(input_b) + 1)
            mlm_labels = [-100] + labels_a + [-100] + labels_b + [-100]
            
            # Padding
            padding_len = self.max_len - len(input_ids)
            attention_mask = [True] * len(input_ids) + [False] * padding_len
            input_ids += [self.tokenizer.pad_token_id] * padding_len
            token_type_ids += [0] * padding_len
            mlm_labels += [-100] * padding_len
            
            yield {
                "input_ids": torch.tensor(input_ids),
                "token_type_ids": torch.tensor(token_type_ids),
                "attention_mask": torch.tensor(attention_mask),
                "mlm_labels": torch.tensor(mlm_labels),
                "nsp_labels": torch.tensor(label_nsp)
            }

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 加载 Tokenizer (使用 HuggingFace AutoTokenizer)
    print(f"[*] 加载预训练分词器: {args.tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    
    # 2. 构造数据集 (参考 train_tokenizer 的 dataset 加载逻辑)
    datasets = []
    if "wiki" in args.datasets:
        datasets.append(WikiDataset(args.wiki_path))
    if "news" in args.datasets:
        datasets.append(NewsDataset(args.news_path))
    
    corpus = MixedCorpusDataset(datasets) if len(datasets) > 1 else datasets[0]
    train_dataset = BERTPretrainDataset(corpus, tokenizer, max_len=args.max_len)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size)
    
    # 3. 初始化模型
    model = BERT(
        vocab_size=len(tokenizer),
        num_classes=2, # 用于 NSP 二分类
        d_model=args.d_model,
        n_heads=args.n_heads,
        num_layers=args.num_layers
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    mlm_criterion = nn.CrossEntropyLoss(ignore_index=-100)
    nsp_criterion = nn.CrossEntropyLoss()
    
    model.train()
    print(f"Starting training on {device}...")
    
    for epoch in range(args.epochs):
        total_mlm_loss = 0
        total_nsp_loss = 0
        
        for i, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            mlm_labels = batch["mlm_labels"].to(device)
            nsp_labels = batch["nsp_labels"].to(device)
            
            optimizer.zero_grad()
            
            # MLM 任务
            mlm_logits = model(input_ids, token_type_ids, attention_mask, task='mlm')
            mlm_loss = mlm_criterion(mlm_logits.view(-1, len(tokenizer)), mlm_labels.view(-1))
            
            # NSP 任务
            nsp_logits = model(input_ids, token_type_ids, attention_mask, task='classify')
            nsp_loss = nsp_criterion(nsp_logits, nsp_labels)
            
            # 联合损失
            loss = 0
            if 'mlm' in args.tasks:
                loss += mlm_loss
                total_mlm_loss += mlm_loss.item()
            if 'nsp' in args.tasks:
                loss += nsp_loss
                total_nsp_loss += nsp_loss.item()
            
            loss.backward()
            optimizer.step()
            
            if i % args.log_interval == 0:
                print(f"Epoch {epoch} | Batch {i} | MLM Loss: {mlm_loss.item():.4f} | NSP Loss: {nsp_loss.item():.4f}")
        
        # 保存模型
        if args.save_path:
            torch.save(model.state_dict(), os.path.join(args.save_path, f"bert_epoch_{epoch}.pt"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BERT 预训练脚本 (MLM + NSP)")
    parser.add_argument("--tokenizer_name", type=str, default="bert-base-multilingual-cased", help="HuggingFace 预训练分词器名称")
    parser.add_argument("--datasets", type=str, nargs='+', default=["wiki"], help="数据集类型: wiki, news")
    parser.add_argument("--wiki_path", type=str, default="data/wiki", help="Path to wiki dataset")
    parser.add_argument("--news_path", type=str, default="data/news", help="Path to news dataset")
    parser.add_argument("--tasks", type=str, nargs='+', default=["mlm", "nsp"], help="Tasks to train: mlm, nsp")
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--save_path", type=str, default="checkpoints/bert")
    
    args = parser.parse_args()
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
        
    train(args)
