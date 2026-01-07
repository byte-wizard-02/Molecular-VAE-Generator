# vocab.py
import json

class SmilesVocab:
    def __init__(self, tokens, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>"):
        self.tokens = [pad_token, bos_token, eos_token] + sorted(list(tokens))
        self.pad_token = pad_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.stoi = {t: i for i, t in enumerate(self.tokens)}
        self.itos = {i: t for i, t in enumerate(self.tokens)}
        self.pad_idx = self.stoi[pad_token]
        self.bos_idx = self.stoi[bos_token]
        self.eos_idx = self.stoi[eos_token]

    def encode(self, smiles, max_len):
        ids = [self.bos_idx] + [self.stoi.get(ch, self.pad_idx) for ch in smiles][: max_len - 2]
        ids.append(self.eos_idx)
        if len(ids) < max_len:
            ids += [self.pad_idx] * (max_len - len(ids))
        return ids

    def decode(self, ids):
        tokens = []
        for i in ids:
            t = self.itos[int(i)]
            if t in [self.pad_token, self.bos_token, self.eos_token]:
                continue
            tokens.append(t)
        return "".join(tokens)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"tokens": self.tokens}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        tokens = data["tokens"]
        pad, bos, eos = tokens[0], tokens[1], tokens[2]
        obj = cls(tokens[3:], pad_token=pad, bos_token=bos, eos_token=eos)
        return obj