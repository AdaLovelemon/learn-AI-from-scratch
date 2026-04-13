import os
import sys
import argparse
import random
import jieba
from tqdm import tqdm

sys.path.append(os.path.dirname(__file__))

from dataset.wiki import WikiDataset
from dataset.news import NewsDataset
from dataset.baike import BaikeQADataset
from dataset.webqa import WebQADataset
from dataset.translation import TranslationDataset
from dataset.mixed import MixedCorpusDataset
from models.tokenizer.BPE import BPETokenizer

# 配置支持的数据集映射和路径 (Dataset Class, Relative Path, Special Mode)
# "{split}" 占位符会在运行时被替换为 'train' 或 'valid'
DATASET_MAPPING = {
    "news2016zh": (NewsDataset, r"news2016zh_{split}.json", None),
    "baike2018qa": (BaikeQADataset, r"baike_qa_{split}.json", None),
    "webtext2019zh": (WebQADataset, r"web_text_zh_{split}.json", None),
    "translation2019zh": (TranslationDataset, r"translation2019zh_{split}.json", 'chinese')
}

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="训练和评估纯 Python 版 BPE 分词器")
    parser.add_argument("--data_root", type=str, default="", help="数据集存放的根目录 (绝对路径可留空)")
    parser.add_argument("--datasets", type=str, nargs="+", 
                        default=["translation2019zh"],
                        help="选择启用哪些数据集 (会自动匹配 _train 和 _valid 拆分进行遍历)")
    parser.add_argument("--vocab_size", type=int, default=5000, help="目标词表大小")
    parser.add_argument("--num_train_samples", type=int, default=-1, help="训练采样的句子数量 (设为-1时遍历全量数据)")
    parser.add_argument("--save_path", type=str, default="mixed_bpe_tokenizer.json", help="分词器保存路径")
    return parser.parse_args()

def build_dataset(data_root, dataset_names, split='train'):
    """根据给定的数据集名称构建混合数据集对象"""
    datasets = []
    for name in dataset_names:
        if name not in DATASET_MAPPING:
            print(f"[-] 未知的数据集名称: {name}")
            continue
            
        # 测试阶段跳过没有验证集的数据集
        if split == 'valid' and name == 'wiki2019zh':
            print(f"[*] {name} 没有验证集划分，测试评估时将跳过。")
            continue
            
        DatasetClass, rel_path, mode = DATASET_MAPPING[name]
        
        # 注入对应的 split 关键词
        if '{split}' in rel_path:
            rel_path = rel_path.format(split=split)
            
        full_path = os.path.join(data_root, rel_path) if data_root else rel_path

        if not os.path.exists(full_path):
            print(f"[-] 数据集文件/目录不存在，跳过: {full_path}")
            continue
            
        print(f"[+] 挂载 [{split}] 数据通道: {name} -> {full_path}")
        
        # 实例化数据加载器
        if mode in ('chinese', 'english', 'pair'):
            datasets.append(DatasetClass(full_path, mode=mode))
        else:
            datasets.append(DatasetClass(full_path))
            
    return MixedCorpusDataset(datasets) if datasets else None

def fetch_samples(dataset, num_samples, desc="抽取语料"):
    """流式获取指定数量的数据文本，防 OOM 或者可控调参"""
    if dataset is None:
        return []
        
    print(f"\n--- 开始{desc} ({'全量' if num_samples <= 0 else f'{num_samples}条'}) ---")
    texts = []
    
    iterator = tqdm(dataset, desc=desc) if num_samples <= 0 else tqdm(dataset, total=num_samples, desc=desc)
    
    for i, text in enumerate(iterator):
        if num_samples > 0 and i >= num_samples:
            break
        texts.append(text)
            
    print(f"[+] 成功{desc} {len(texts)} 条。")
    return texts

def evaluate_tokenizer(tokenizer, test_ds):
    """验证分词器，包含 P/R/F1、压缩率、未知词率等"""
    print("\n>>> 开始全量测试集性能评估 (包含P/R/F1指标，可能耗时稍长)...")
    
    t_chars, t_tokens, t_unks = 0, 0, 0
    true_bounds, pred_bounds, correct_bounds = 0, 0, 0
    count = 0
    unk_id = tokenizer.vocab.get(tokenizer.unk_token)
    
    from tqdm import tqdm
    for text in tqdm(test_ds, desc="评估测试集进度"):
        text_clean = "".join(text.split())  # 去除空格防干扰
        if not text_clean:
            continue
            
        count += 1
        t_chars += len(text_clean)
        
        # BPE 分词与统计
        encoded = tokenizer.encode(text_clean)
        tokens = tokenizer.tokenize(text_clean)
        t_tokens += len(encoded)
        t_unks += encoded.count(unk_id)
        
        # 1. 真实边界生成 (jieba)
        t_b = set()
        pos = 0
        for word in jieba.cut(text_clean):
            pos += len(word)
            t_b.add(pos)
            
        # 2. 预测边界生成 (BPE)
        p_b = set()
        pos = 0
        for t in tokens:
            w_len = len(t) - 4 if t.endswith('</w>') else len(t)
            pos += w_len
            p_b.add(pos)
            
        # 3. 边界统计
        true_bounds += len(t_b)
        pred_bounds += len(p_b)
        correct_bounds += len(t_b.intersection(p_b))
            
    _print_eval_report(tokenizer, count, t_chars, t_tokens, t_unks, true_bounds, pred_bounds, correct_bounds)

def _print_eval_report(tokenizer, count, t_chars, t_tokens, t_unks, true_b, pred_b, corr_b):
    """统一格式化输出评估报表"""
    comp_ratio = t_chars / t_tokens if t_tokens > 0 else 0
    unk_rate = t_unks / t_tokens if t_tokens > 0 else 0
    
    precision = corr_b / pred_b if pred_b > 0 else 0
    recall = corr_b / true_b if true_b > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print("\n================ 测试集全量性能评估 ================")
    print(f"总评估样本数:       {count}")
    print(f"词汇表大小 (Vocab): {len(tokenizer.vocab)}")
    print(f"总处理字符数:       {t_chars}")
    print(f"总处理Token数:      {t_tokens}")
    print(f"压缩率(Char/Tok):   {comp_ratio:.4f}  (越大说明多字符词合并效果越好)")
    print(f"未登录词率(OOV):    {unk_rate:.4%}  (低于1%表现较佳)")
    print("-" * 46)
    print("基于 Jieba 分词基准的边界匹配指标：")
    print(f"准确率 (Precision): {precision:.4f}")
    print(f"召回率 (Recall):    {recall:.4f}")
    print(f"F1 值  (F1 Score):  {f1:.4f}")
    print("==================================================\n")

def show_sample(tokenizer, test_ds):
    """从测试集中抽一条数据展示直观效果"""
    print("--- 随机样例可视化 ---")
    try:
        sample_text = next(iter(test_ds))[:150]
        sample_text = sample_text.replace('\n', ' ')
        print(f"原文片段: {sample_text}")
        print(f"分词结果: {tokenizer.tokenize(sample_text)}")
    except StopIteration:
        print("[-] 无测试样例可供展示。")

def main():
    args = parse_args()
    print("=" * 45)
    print("      基于混合多源语料的 BPE 训练与评估")
    print("=" * 45)
    
    data_root = os.path.join(os.path.dirname(__file__), args.data_root) if args.data_root else ""
    
    # 1. 准备并读取训练数据
    print("\n>>> [1/3] 准备训练集...")
    train_ds = build_dataset(data_root, args.datasets, split='train')
    train_texts = fetch_samples(train_ds, args.num_train_samples, desc="提取训练语料")
    if not train_texts:
        print("[-] 无有效的训练数据流，程序退出。")
        return

    # 2. 训练分词器并保存
    print(f"\n>>> [2/3] 开始训练 BPETokenizer (目标词表大小: {args.vocab_size})...")
    tokenizer = BPETokenizer(vocab_size=args.vocab_size, unk_token="<UNK>")
    tokenizer.train(train_texts, verbose=True)
    
    save_file = os.path.join(os.path.dirname(__file__), args.save_path)
    tokenizer.save(save_file)
    print(f"[+] 词表训练完成！分词器网络参数已固化至：{save_file}")

    # 3. 测试集评估与展示
    print("\n>>> [3/3] 进入测试集全量流式评估环节...")
    test_ds = build_dataset(data_root, args.datasets, split='valid')
    if test_ds:
        evaluate_tokenizer(tokenizer, test_ds)
        show_sample(tokenizer, test_ds)
    else:
        print("[-] 无有效的验证数据，跳过评估。")

    print("最终的词表")
    print(tokenizer.vocab)

if __name__ == "__main__":
    main()
