import os
import json
from torch.utils.data import IterableDataset

class WikiDataset(IterableDataset):
    """
    维基百科json版 (wiki2019zh) 数据集加载器。
    由于 wiki_zh 是以文件目录，目录底下有很多没有后缀的文件形式存储的，
    此加载器会遍历指定目录下的所有文件并逐行读取 json。
    """
    def __init__(self, dir_path):
        super().__init__()
        self.dir_path = dir_path

    def __iter__(self):
        if not os.path.exists(self.dir_path):
            return
            
        # 如果传入的是单文件，回退处理
        if os.path.isfile(self.dir_path):
            yield from self._read_file(self.dir_path)
            return

        # 遍历目录下的所有文件
        for root, dirs, files in os.walk(self.dir_path):
            for file in files:
                file_path = os.path.join(root, file)
                yield from self._read_file(file_path)

    def _read_file(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    title = data.get("title", "")
                    text = data.get("text", "")
                    
                    # 组合后返回
                    if title and text:
                        yield f"{title}\n\n{text}"
                    elif text:
                        yield text
                    elif title:
                        yield title
                except json.JSONDecodeError:
                    continue
