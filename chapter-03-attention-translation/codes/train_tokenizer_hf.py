import os
import sys
import argparse
import time

sys.path.append(os.path.dirname(__file__))

from dataset.wiki import WikiDataset
from dataset.news import NewsDataset
from dataset.baike import BaikeQADataset
from dataset.webqa import WebQADataset
from dataset.translation import TranslationDataset
from dataset.mixed import MixedCorpusDataset

# 引入真实的工业级分词库 (底层为 Rust)
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

DATASET_MAPPING = {
    "wiki2019zh": (WikiDataset, r"wiki_zh"),  # wiki 为目录
    "news2016zh": (NewsDataset, r"news2016zh_{split}.json"),
    "baike2018qa": (BaikeQADataset, r"baike_qa_{split}.json"),
    "webtext2019zh": (WebQADataset, r"web_text_zh_{split}.json"),
    "translation2019zh": (TranslationDataset, r"translation2019zh_{split}.json")
}

def build_dataset(data_root, dataset_names, split='train'):
    datasets = []
    for name in dataset_names:
        if name not in DATASET_MAPPING:
            print(f"[-] 未知的数据集：{name}")
            continue
            
        # 训练时可以忽略它没有 _valid 这件事，但如果是测试时要看情况
        if split == 'valid' and name == 'wiki2019zh':
            continue
            
        DatasetClass, rel_path = DATASET_MAPPING[name]
        
        # 替换对应的 split 格式
        if '{split}' in rel_path:
            rel_path = rel_path.format(split=split)
            
        full_path = os.path.join(data_root, rel_path) if data_root else rel_path
            
        if not os.path.exists(full_path):
            print(f"[-] 不存在，跳过：{full_path}")
            continue
            
        print(f"[+] 挂载流式 [{split}] 数据通道: {name}")
        if name == "translation2019zh":
            datasets.append(DatasetClass(full_path, mode='chinese'))
        else:
            datasets.append(DatasetClass(full_path))
            
    if not datasets:
        return None
    return MixedCorpusDataset(datasets)

def batch_iterator(dataset, batch_size=10000):
    """
    批量产生器：从混流数据集中拿出数据，打包给 Rust 底层以进一步提升 I/O 效率
    """
    batch = []
    for text in dataset:
        batch.append(text)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch

def main():
    parser = argparse.ArgumentParser(description="工业级流式海量 BPE 训练实战")
    parser.add_argument("--data_root", type=str, default="", help="存放数据集的根目录 (绝对路径则置空)")
    parser.add_argument("--datasets", type=str, nargs="+", 
                        default=["wiki2019zh", "news2016zh", "baike2018qa", "webtext2019zh", "translation2019zh"],
                        help="选择提取哪些数据集来训练大模型词汇表")
    parser.add_argument("--vocab_size", type=int, default=50000, help="真实的工业级词表大小 (如 50000)")
    parser.add_argument("--save_path", type=str, default="industrial_bpe_tokenizer.json", help="保存路径")
    args = parser.parse_args()

    print("=" * 60)
    print(" 🚀 工业级流式 BPE 训练流水线 (Rust Powered)")
    print("=" * 60)
    
    data_root = os.path.join(os.path.dirname(__file__), args.data_root) if args.data_root else ""
    train_ds = build_dataset(data_root, args.datasets, split='train')
    if train_ds is None:
        print("[-] 找不到任何数据文件，退出。")
        return

    # ========================================================
    # 工业级 Tokenizer 构建流程
    # ========================================================
    
    # 1. 定义底层模型为 BPE
    # unk_token 用于兜底未知字符
    tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
    
    # 2. 定义预分词器 (Pre-tokenizer)
    # 对于中文，我们不依赖空格分词，直接按底层字节 (ByteLevel) 级别进行切分，
    # 这是 GPT-2、RoBERTa 和当今诸多大模型（包含 LLaMA 等）的共同做法。
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    
    # 3. 定义解码器 (Decoder)
    tokenizer.decoder = decoders.ByteLevel()

    # 4. 配置训练器 (Trainer)
    # 设定特殊标记（Special Tokens），设定工业级词表上限参数
    # initial_alphabet 可以强制让一些单字符进入词表防止 OOV
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        show_progress=True,
        special_tokens=["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<SEP>", "<CLS>"]
    )

    print(f"\n[+] 开始将海量混流数据源源不断地送入底层 Rust 引擎 ...")
    print(f"[+] 目标词表大小: {args.vocab_size}, 预计耗时几分钟。（这若是纯 Python，你需要等上几个星期！）")
    
    start_time = time.time()
    
    # 激动人心的一步：直接从 Python 生成器流式训练！不会在内存中保留千万文本矩阵！
    tokenizer.train_from_iterator(batch_iterator(train_ds, batch_size=20000), trainer=trainer)
    
    end_time = time.time()
    print(f"\n[!] 训练历时: {(end_time - start_time) / 60:.2f} 分钟！")

    # ========================================================
    
    # 保存该工业级 Tokenizer
    save_file = os.path.join(os.path.dirname(__file__), args.save_path)
    tokenizer.save(save_file)
    print(f"[+] 神奇的工业级大模型分词器已保存至: {save_file}")
    
    # 测试一下编码
    print("\n--- 真实的 ByteLevel BPE 效果展示 ---")
    test_str = "人工智能的发展正在深刻地改变着世界！AI is changing the world."
    
    encoded = tokenizer.encode(test_str)
    
    print(f"原文: {test_str}")
    # 工业界的分词可以完美应对中英文混合，并将它们精准缩编
    print(f"Token IDs: {encoded.ids}")
    print(f"切分后的视觉片段 (Tokens): {encoded.tokens}")
    # 验证是否无损还原
    print(f"还原本貌 (Decode): {tokenizer.decode(encoded.ids)}")

if __name__ == "__main__":
    main()
