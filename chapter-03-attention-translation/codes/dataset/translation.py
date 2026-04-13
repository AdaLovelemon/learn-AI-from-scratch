import json
from torch.utils.data import IterableDataset

class TranslationDataset(IterableDataset):
    """
    翻译语料 (translation2019zh) 数据集加载器。
    结构: {"english": <english>, "chinese": <chinese>}
    支持在初始化时选择返回模式：仅中文、仅英文，或者返回中英字典(用于翻译任务)。
    """
    def __init__(self, file_path, mode='chinese'):
        """
        mode: 
            'chinese' - 仅返回中文，用于训练中文BPE或预训练中文模型
            'english' - 仅返回英文
            'pair'    - 返回 {"en": english, "zh": chinese} 的字典
        """
        super().__init__()
        self.file_path = file_path
        self.mode = mode

    def __iter__(self):
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    cn = data.get("chinese", "")
                    en = data.get("english", "")
                    
                    if self.mode == 'chinese' and cn:
                        yield cn
                    elif self.mode == 'english' and en:
                        yield en
                    elif self.mode == 'pair' and cn and en:
                        yield {"zh": cn, "en": en}
                except json.JSONDecodeError:
                    continue
