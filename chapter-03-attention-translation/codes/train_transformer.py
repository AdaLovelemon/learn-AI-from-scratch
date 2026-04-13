import os
import sys
import argparse
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
from transformers import AutoTokenizer

sys.path.append(os.path.dirname(__file__))

from dataset.translation import TranslationDataset
from models.transformer import Transformer, create_padding_mask, create_causal_mask, combine_masks

def parse_args():
    parser = argparse.ArgumentParser(description="训练 Transformer 翻译模型 (使用预训练 tokenizer)")
    parser.add_argument("--data_root", type=str, default="", help="数据集存放的根目录 (绝对路径或相对路径)")
    parser.add_argument("--train_file", type=str, default="translation2019zh_train.json")
    parser.add_argument("--valid_file", type=str, default="translation2019zh_valid.json")
    parser.add_argument("--tokenizer_name", type=str, default="bert-base-multilingual-cased", help="预训练的分词器名称")
    
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    
    return parser.parse_args()

def collate_fn(batch, tokenizer, max_len, pad_id, bos_id, eos_id):
    src_batch, tgt_in_batch, tgt_out_batch = [], [], []
    for item in batch:
        zh_text, en_text = item["zh"], item["en"]
        
        # 英文编码作为源语言，中文编码作为目标语言
        # return_tensors='pt'
        src_tokens = tokenizer.encode(en_text, add_special_tokens=False)[:max_len - 2]
        tgt_tokens = tokenizer.encode(zh_text, add_special_tokens=False)[:max_len - 2]
        
        src_seq = [bos_id] + src_tokens + [eos_id]
        tgt_seq_in = [bos_id] + tgt_tokens
        tgt_seq_out = tgt_tokens + [eos_id]
        
        src_batch.append(torch.tensor(src_seq, dtype=torch.long))
        tgt_in_batch.append(torch.tensor(tgt_seq_in, dtype=torch.long))
        tgt_out_batch.append(torch.tensor(tgt_seq_out, dtype=torch.long))
        
    src_padded = torch.nn.utils.rnn.pad_sequence(src_batch, batch_first=True, padding_value=pad_id)
    tgt_in_padded = torch.nn.utils.rnn.pad_sequence(tgt_in_batch, batch_first=True, padding_value=pad_id)
    tgt_out_padded = torch.nn.utils.rnn.pad_sequence(tgt_out_batch, batch_first=True, padding_value=pad_id)
    
    return src_padded, tgt_in_padded, tgt_out_padded

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 1. 加载分词器
    print(f"[*] 加载预训练分词器: {args.tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    
    # 获取特殊标记的ID
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    bos_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    eos_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    
    if bos_id is None: bos_id = pad_id + 1
    if eos_id is None: eos_id = pad_id + 2
    
    vocab_size = tokenizer.vocab_size
    print(f"[*] 词表大小: {vocab_size}, PAD: {pad_id}, BOS: {bos_id}, EOS: {eos_id}")
    
    # 2. 准备数据集
    train_path = os.path.join(args.data_root, args.train_file) if args.data_root else args.train_file
    valid_path = os.path.join(args.data_root, args.valid_file) if args.data_root else args.valid_file
    print(f"[*] 训练集路径: {train_path}")
    print(f"[*] 验证集路径: {valid_path}")
    
    train_ds = TranslationDataset(train_path, mode='pair')
    valid_ds = TranslationDataset(valid_path, mode='pair')
    
    # 注意 IterableDataset 需要自定义 DataLoader
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, 
                              collate_fn=lambda b: collate_fn(b, tokenizer, args.max_len, pad_id, bos_id, eos_id))
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, 
                              collate_fn=lambda b: collate_fn(b, tokenizer, args.max_len, pad_id, bos_id, eos_id))
                              
    # 3. 初始化模型
    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        num_encoder_layers=args.num_layers,
        num_decoder_layers=args.num_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        pad_token_id=pad_id
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    
    # 4. 训练循环
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        steps = 0
        
        # 训练代码：由于 IterableDataset 可能不支持 len()，使用 tqdm 包装
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]")
        for src, tgt_in, tgt_out in pbar:
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            
            # 生成掩码
            src_mask = create_padding_mask(src, pad_id).to(device)
            tgt_padding_mask = create_padding_mask(tgt_in, pad_id).to(device)
            tgt_causal_mask = create_causal_mask(tgt_in.size(1), device=device)
            tgt_mask = combine_masks(tgt_padding_mask, tgt_causal_mask)
            
            optimizer.zero_grad()
            logits = model(src, tgt_in, src_mask, tgt_mask)
            
            loss = criterion(logits.view(-1, vocab_size), tgt_out.view(-1))
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            steps += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        print(f"==> Epoch {epoch} 训练平均 Loss: {total_loss / steps:.4f}")
        
        # 5. 验证循环
        model.eval()
        val_loss = 0
        val_steps = 0
        with torch.no_grad():
            for src, tgt_in, tgt_out in tqdm(valid_loader, desc=f"Epoch {epoch}/{args.epochs} [Valid]"):
                src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
                
                src_mask = create_padding_mask(src, pad_id).to(device)
                tgt_padding_mask = create_padding_mask(tgt_in, pad_id).to(device)
                tgt_causal_mask = create_causal_mask(tgt_in.size(1), device=device)
                tgt_mask = combine_masks(tgt_padding_mask, tgt_causal_mask)
                
                logits = model(src, tgt_in, src_mask, tgt_mask)
                loss = criterion(logits.view(-1, vocab_size), tgt_out.view(-1))
                val_loss += loss.item()
                val_steps += 1
                
        if val_steps > 0:
            print(f"==> Epoch {epoch} 验证平均 Loss: {val_loss / val_steps:.4f}")
            
    print("\n[+] 训练完成！")
    # 可以选择保存模型权重
    save_path = os.path.join(os.path.dirname(__file__), "transformer_translation_model.pth")
    torch.save(model.state_dict(), save_path)
    print(f"[*] 模型权重已保存至 {save_path}")
    
    # 6. 简易测试推理示例
    print("\n--- 简单推理测试 ---")
    model.eval()
    test_sentence = "Hello, how are you?"
    print(f"输入: {test_sentence}")
    src_tokens = [bos_id] + tokenizer.encode(test_sentence, add_special_tokens=False) + [eos_id]
    src_tensor = torch.tensor(src_tokens, dtype=torch.long).unsqueeze(0).to(device)
    
    with torch.no_grad():
        generated = model.generate(src_tensor, bos_id, eos_id, max_len=50, device=device)
        generated_list = generated.squeeze(0).tolist()
        # 清除特殊字符并解码
        generated_list = [idx for idx in generated_list if idx not in [pad_id, bos_id, eos_id]]
        translated = tokenizer.decode(generated_list)
        print(f"模型输出预测: {translated}")

if __name__ == "__main__":
    main()