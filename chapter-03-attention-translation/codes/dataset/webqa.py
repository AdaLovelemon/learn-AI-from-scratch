import json
from torch.utils.data import IterableDataset

class WebQADataset(IterableDataset):
    """
    社区问答json版 (webtext2019zh) 数据集加载器。
    结构: {"qid":<qid>, "title":<title>, "desc":<desc>, "topic":<topic>, "content":<content>, ...}
    提取时将标题（问题）、描述和回复（内容）拼接。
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
                    content = data.get("content", "")
                    
                    parts = [p for p in [title, desc, content] if p]
                    if parts:
                        yield "\n".join(parts)
                except json.JSONDecodeError:
                    continue
