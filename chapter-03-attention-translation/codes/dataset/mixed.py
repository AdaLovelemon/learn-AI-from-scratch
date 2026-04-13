import random
from torch.utils.data import IterableDataset

class MixedCorpusDataset(IterableDataset):
    """
    混合多源语料加载器。
    用于将多个数据集（通常都是 IterableDataset）混合抽取。
    非常适合用于联合不同数据源进行 BPE 分词器训练和预训练 Transformer 模型。
    """
    def __init__(self, datasets, probabilities=None):
        """
        datasets: list，传入实例化的各类 IterableDataset，例如 [WikiDataset，NewsDataset]
        probabilities: list，从各个数据集中采样的概率。默认为均匀采样。
        """
        super().__init__()
        self.datasets = datasets
        # 如果不提供概率，则均匀采样
        if probabilities is None:
            self.probabilities = [1.0 / len(datasets)] * len(datasets)
        else:
            assert len(datasets) == len(probabilities)
            self.probabilities = probabilities

    def __iter__(self):
        # 为每一个 dataset 创建独立的迭代器
        iterators = [iter(d) for d in self.datasets]
        # 记录仍然有数据产出的迭代器索引
        active_indices = list(range(len(iterators)))
        # 对应的活跃迭代器的采样权重
        active_probs = list(self.probabilities)

        while active_indices:
            # 权重归一化
            total_prob = sum(active_probs)
            normalized_probs = [p / total_prob for p in active_probs]
            
            # 按照指定的概率挑选一个迭代器的索引
            chosen_index_of_active = random.choices(
                range(len(active_indices)),
                weights=normalized_probs
            )[0]
            
            real_idx = active_indices[chosen_index_of_active]
            
            try:
                # 尝试从选中的迭代器中拿一条数据
                yield next(iterators[real_idx])
            except StopIteration:
                # 如果这个迭代器已经被抽干了，就把它从可用名单里剔除
                active_indices.pop(chosen_index_of_active)
                active_probs.pop(chosen_index_of_active)
