import json
from torch.utils.data import Dataset

class PairDataset(Dataset):
    """Each line in pairs.jsonl:
    {"query": "...", "pos_doc": "...", "neg_doc": "... (optional)"}
    """
    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as f:
            self.rows = [json.loads(l) for l in f]
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        return r["query"], r["pos_doc"], r.get("neg_doc")
