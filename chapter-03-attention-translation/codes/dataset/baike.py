import json
from torch.utils.data import IterableDataset

class BaikeQADataset(IterableDataset):
    """
    百科类问答json版 (baike2018qa) 数据集加载器。
    结构: {"qid":<qid>, "category":<category>, "title":<title>, "desc":<desc>, "answer":<answer>}
    提取时将标题（问题）、描述和回答拼接。
    """
    def __init__(self, file_path):
        super().__init__()
        self.file_path = file_path

    def __iter__(self):
        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    title = data.get("title", "")
                    desc = data.get("desc", "")
                    answer = data.get("answer", "")
                    
                    parts = [p for p in [title, desc, answer] if p]
                    if parts:
                        yield "\n".join(parts)
                except json.JSONDecodeError:
                    continue
