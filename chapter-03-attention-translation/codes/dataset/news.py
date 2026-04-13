import json
from torch.utils.data import IterableDataset

class NewsDataset(IterableDataset):
    """
    新闻语料json版 (news2016zh) 数据集加载器。
    每条记录包含: {'news_id':<news_id>, 'title':<title>, 'content':<content>, ...}
    提取时将标题、描述、正文进行拼接返回。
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
                    
                    # 按存在的内容进行非空拼接
                    parts = [p for p in [title, desc, content] if p]
                    if parts:
                        yield "\n".join(parts)
                except json.JSONDecodeError:
                    continue
