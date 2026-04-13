import re
from collections import defaultdict, Counter
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm

class BPETokenizer:
    """Byte Pair Encoding (BPE) 分词器"""
    
    def __init__(self, vocab_size: int = 1000, unk_token: str = "<UNK>"):
        """
        Args:
            vocab_size: 目标词表大小（包含所有基础字符和特殊标记）
            unk_token: 未知词标记
        """
        self.vocab_size = vocab_size
        self.unk_token = unk_token
        self.merges: Dict[Tuple[str, str], str] = {}  # 合并规则：(a, b) -> ab
        self.vocab: Dict[str, int] = {}               # 词表：token -> id
        
    def _prepare_corpus(self, texts: List[str]) -> Dict[Tuple[str, ...], int]:
        """将语料中的每个单词拆分为字符组元组，并利用 Counter 提前聚合词频，极大节省内存和时间"""
        word_freqs = Counter()
        for text in texts:
            words = re.findall(r"\w+|[^\w\s]", text)
            for word in words:
                word_freqs[word] += 1
                
        # 转换为带权重字典: {('l', 'o', 'v', 'e', '</w>'): 150}
        corpus = {}
        for word, freq in word_freqs.items():
            chars = tuple(list(word) + ["</w>"])
            corpus[chars] = freq
            
        return corpus
    
    def _get_stats(self, corpus: Dict[Tuple[str, ...], int]) -> Dict[Tuple[str, str], int]:
        """统计字典中相邻符号对的频次 (需乘上该词的全局权重频次)"""
        pairs = defaultdict(int)
        for word_tuple, freq in corpus.items():
            for i in range(len(word_tuple) - 1):
                pairs[(word_tuple[i], word_tuple[i + 1])] += freq
        return pairs
    
    def _merge_pair(self, corpus: Dict[Tuple[str, ...], int], pair: Tuple[str, str]) -> Dict[Tuple[str, ...], int]:
        """在去重汇总后的字典词表上合并对，而不是重新创建一千万个列表"""
        a, b = pair
        new_corpus = {}
        for word_tuple, freq in corpus.items():
            # 这里如果单词里没包含待合并的字符，直接放过去
            if a not in word_tuple or b not in word_tuple:
                new_corpus[word_tuple] = freq
                continue
                
            new_word = []
            i = 0
            while i < len(word_tuple):
                if i < len(word_tuple) - 1 and word_tuple[i] == a and word_tuple[i + 1] == b:
                    new_word.append(a + b)  # 合并
                    i += 2
                else:
                    new_word.append(word_tuple[i])
                    i += 1
            new_corpus[tuple(new_word)] = freq
        return new_corpus
    
    def train(self, texts: List[str], verbose: bool = False):
        """
        在给定文本上训练 BPE 分词器
        """
        # 1. 准备语料：每个单词拆分为字符序列
        if verbose:
            print("正在将语料拆分为字符序列并全局聚合词频...")
            iterator = tqdm(texts, desc="预处理与聚合语料")
        else:
            iterator = texts

        corpus = self._prepare_corpus(iterator)
        if verbose:
            print(f"数据聚合完毕！去重后的独立词元数量: {len(corpus)}")
        
        # 2. 初始化词表：所有基础字符（含 </w>）
        base_vocab = set()
        for word_tuple in corpus.keys():
            base_vocab.update(word_tuple)
        
        # 将特殊标记排在词表最前面（索引 0, 1, 2, 3...）
        special_tokens = [self.unk_token, "<PAD>", "<BOS>", "<EOS>"]
        final_vocab = list(special_tokens)
        
        # 加上语料中的基础字符（去重后排序）
        base_chars = sorted([char for char in base_vocab if char not in special_tokens])
        final_vocab.extend(base_chars)
        
        self.vocab = {tok: i for i, tok in enumerate(final_vocab)}
        if verbose:
            print(f"初始词表大小: {len(self.vocab)}")
        
        # 3. 迭代合并
        num_merges = self.vocab_size - len(self.vocab)
        if num_merges <= 0:
            print(f"\n[Warning] 设定的 vocab_size ({self.vocab_size}) 小于或等于抽取出的基础字符表大小 ({len(self.vocab)})。")
            print("[Warning] 由于中文字符丰富以及特殊符号极多，基础字符数轻易破万。建议指定更大的 vocab_size (例如 20000 或 50000)！当前将跳过字符合并操作。")
            num_merges = 0
        
        if num_merges > 0:
            iterator = tqdm(range(num_merges), desc="训练 BPE 合并规则") if verbose else range(num_merges)
            for i in iterator:
                pairs = self._get_stats(corpus)
                if not pairs:
                    break
                best_pair = max(pairs, key=pairs.get)  # 频次最高的相邻对
                corpus = self._merge_pair(corpus, best_pair)
                
                # 记录合并规则和更新词表
                new_token = best_pair[0] + best_pair[1]
                self.merges[best_pair] = new_token
                self.vocab[new_token] = len(self.vocab)
                
                if verbose:
                    # 使用 tqdm 时，通过 set_postfix 动态更新当前进度信息，避免原先 print 导致的一直刷屏
                    if hasattr(iterator, 'set_postfix'):
                        iterator.set_postfix({'merging': f"{best_pair[0]}+{best_pair[1]}", 'freq': pairs[best_pair]})
                    elif (i + 1) % 100 == 0:
                        print(f"合并 {i + 1}/{num_merges}: {best_pair} -> {new_token}, 频次: {pairs[best_pair]}")
        
        if verbose:
            print(f"训练完成，最终词表大小: {len(self.vocab)}")
    
    def tokenize(self, text: str) -> List[str]:
        """将文本分词为 token 序列"""
        # 预处理：按单词拆分并转为字符序列（加 </w>）
        words = re.findall(r"\w+|[^\w\s]", text)
        tokens = []
        for word in words:
            chars = list(word) + ["</w>"]
            # 反复应用合并规则，直到无法再合并
            while len(chars) > 1:
                # 找到当前序列中在合并规则里优先级最高的相邻对
                # 规则按照训练时的顺序（即频次高低）应用
                min_index = float("inf")
                target_pair = None
                for pair in self.merges:
                    for i in range(len(chars) - 1):
                        if chars[i] == pair[0] and chars[i + 1] == pair[1]:
                            # 因为规则是按频次高低顺序存储的（Python 3.7+ dict 保持插入顺序）
                            # 所以第一次遇到的就是最高优先级的
                            if i < min_index:
                                min_index = i
                                target_pair = pair
                if target_pair is None:
                    break
                # 合并找到的 pair
                a, b = target_pair
                i = min_index
                chars = chars[:i] + [a + b] + chars[i + 2:]
            # 去掉单词结束符，但保留为独立的 token（常规 BPE 会将 </w> 作为词边界标记）
            # 这里直接将 </w> 保留在 token 中，例如 "love</w>" 表示单词 love
            tokens.extend(chars)
        # 处理未知字符（简单起见，此实现中基础字符已覆盖所有输入，故省略 UNK 逻辑）
        return tokens
    
    def encode(self, text: str) -> List[int]:
        """将文本编码为 token ID 序列"""
        tokens = self.tokenize(text)
        return [self.vocab.get(tok, self.vocab[self.unk_token]) for tok in tokens]
    
    def decode(self, ids: List[int]) -> str:
        """将 token ID 序列解码为原始文本"""
        id_to_token = {v: k for k, v in self.vocab.items()}
        tokens = [id_to_token.get(i, self.unk_token) for i in ids]
        # 拼接 tokens，移除 </w> 并替换为空格
        text = ""
        for tok in tokens:
            if tok.endswith("</w>"):
                text += tok[:-4] + " "
            else:
                text += tok
        return text.strip()
    
    def save(self, path: str):
        """保存分词器（合并规则和词表）"""
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "vocab_size": self.vocab_size,
                "unk_token": self.unk_token,
                "merges": {f"{k[0]} {k[1]}": v for k, v in self.merges.items()},
                "vocab": self.vocab
            }, f, ensure_ascii=False, indent=2)
    
    def load(self, path: str):
        """加载分词器"""
        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab_size = data["vocab_size"]
        self.unk_token = data["unk_token"]
        self.merges = {tuple(k.split()): v for k, v in data["merges"].items()}
        self.vocab = data["vocab"]