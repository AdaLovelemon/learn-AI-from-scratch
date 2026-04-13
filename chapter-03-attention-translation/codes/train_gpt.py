import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset
import argparse
import os
import random

from dataset.wiki import WikiDataset
from dataset.news import NewsDataset
from dataset.mixed import MixedCorpusDataset

from models.gpt import GPT

# 使用 HuggingFace 的 AutoTokenizer (通常 GPT 推荐用 gpt2 或类似词字节级 BPE)
from transformers import AutoTokenizer

class GPTPretrainDataset(IterableDataset):
    """
    针对 GPT 预训练的数据包装器，支持自回归语言建模 (Causal LM)。
    """
    def __init__(self, corpus_dataset, tokenizer, max_len=512):
        super().__init__()
        self.corpus = corpus_dataset
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __iter__(self):
        for text in self.corpus:
            # 使用 tokenizer 处理文本
            # GPT 是自回归模型，输入和标签通常是错开一位的相同序列
            encodings = self.tokenizer(
                text, 
                truncation=True, 
                max_length=self.max_len, 
                padding=False, # IterableDataset 内部手动处理 padding 或截断
                add_special_tokens=True
            )
            
            input_ids = encodings['input_ids']
            
            # 如果文本太短，跳过
            if len(input_ids) < 10:
                continue

            # 构造输入和标签 (labels)
            # 在 PyTorch 的 CrossEntropyLoss 中，labels 内部通常会自动 shift
            # 但为了严谨，我们通常在 Dataset 层面明确：
            # input: [ids[0], ..., ids[N-1]]
            # target: [ids[1], ..., ids[N]]
            
            # 这里我们直接输出整段，让模型在 forward 之后计算 loss 时进行 shift
            # 特殊处理：Padding 到 max_len
            padding_len = self.max_len - len(input_ids)
            attention_mask = [True] * len(input_ids) + [False] * padding_len
            input_ids += [self.tokenizer.pad_token_id] * padding_len
            
            yield {
                "input_ids": torch.tensor(input_ids),
                "attention_mask": torch.tensor(attention_mask),
                "labels": torch.tensor(input_ids)  # 标签和输入相同，损失函数内会做 shift
            }

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 加载 Tokenizer
    print(f"[*] 加载预训练分词器: {args.tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    # GPT 这种模型如果没有 pad_token，需要手动指定一个
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 2. 构造数据集    
    datasets = []
    if "wiki" in args.datasets:
        datasets.append(WikiDataset(args.wiki_path))
    if "news" in args.datasets:
        datasets.append(NewsDataset(args.news_path))
    
    if not datasets:
        raise ValueError("请至少指定一个有效的数据集路径。")

    corpus = MixedCorpusDataset(datasets) if len(datasets) > 1 else datasets[0]
    train_dataset = GPTPretrainDataset(corpus, tokenizer, max_len=args.max_len)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size)
    
    # 3. 初始化 GPT 模型
    model = GPT(
        vocab_size=len(tokenizer),
        d_model=args.d_model,
        n_heads=args.n_heads,
        num_layers=args.num_layers,
        max_seq_len=args.max_len,
        dropout=args.dropout
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    
    model.train()
    print(f"Starting GPT training on {device}...")
    
    for epoch in range(args.epochs):
        total_loss = 0
        for i, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            
            # Forward: (batch, seq_len, vocab_size)
            logits = model(input_ids, attention_mask=attention_mask)
            
            # GPT 损失计算：自回归偏移 (Shift)
            # logits: [batch, seq_len - 1, vocab_size] (去掉最后一个预测)
            # labels: [batch, seq_len - 1] (去掉第一个输入)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            
            loss = criterion(shift_logits.view(-1, len(tokenizer)), shift_labels.view(-1))
            
            loss.backward()
            # 梯度裁剪以防止梯度爆炸（GPT 训练常用）
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            
            if i % args.log_interval == 0:
                print(f"Epoch {epoch} | Batch {i} | Loss: {loss.item():.4f}")
        
        # 每个 epoch 保存一次
        if args.save_path:
            save_file = os.path.join(args.save_path, f"gpt_epoch_{epoch}.pt")
            torch.save(model.state_dict(), save_file)
            print(f"[*] Saved model to {save_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPT 预训练脚本 (Causal LM)")
    parser.add_argument("--tokenizer_name", type=str, default="gpt2", help="HuggingFace 分词器名称 (建议用 gpt2)")
    parser.add_argument("--datasets", type=str, nargs='+', default=["wiki"], help="数据集: wiki, news")
    parser.add_argument("--wiki_path", type=str, default="data/wiki", help="Path to wiki dataset")
    parser.add_argument("--news_path", type=str, default="data/news", help="Path to news dataset")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--n_heads", type=int, default=12)
    parser.add_argument("--num_layers", type=int, default=12)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_path", type=str, default="checkpoints/gpt")
    
    args = parser.parse_args()
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path, exist_ok=True)
        
    train(args)
