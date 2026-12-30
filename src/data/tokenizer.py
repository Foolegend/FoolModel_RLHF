"""字符级分词器。玩具任务字符集很小，字符级足够且直观。"""

import json


class CharTokenizer:
    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"

    def __init__(self, chars):
        self.itos = [self.PAD, self.BOS, self.EOS] + sorted(set(chars))
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2

    @property
    def vocab_size(self):
        return len(self.itos)

    @classmethod
    def from_texts(cls, texts):
        chars = set()
        for t in texts:
            chars.update(t)
        return cls(chars)

    def encode(self, text, add_eos=False):
        ids = [self.stoi[c] for c in text if c in self.stoi]
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i >= 3)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.itos}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls([])
        tok.itos = data["itos"]
        tok.stoi = {c: i for i, c in enumerate(tok.itos)}
        return tok
