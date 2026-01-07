# utils.py
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from vocab import SmilesVocab

class SmilesDataset(Dataset):
    def __init__(self, smiles_list, vocab, max_len=64):
        self.smiles_list = smiles_list
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        s = self.smiles_list[idx]
        ids = self.vocab.encode(s, self.max_len)
        length = min(len(s) + 2, self.max_len)
        return torch.tensor(ids, dtype=torch.long), length

def collate_fn(batch):
    xs, lens = zip(*batch)
    xs = torch.stack(xs, dim=0)
    lens = torch.tensor(lens, dtype=torch.long)
    return xs, lens

def load_smiles(path, n_max=None):
    # expects one SMILES per line, or a single-column CSV
    df = pd.read_csv(path, header=None)
    smiles = df.iloc[:, 0].astype(str).tolist()
    if n_max:
        smiles = smiles[:n_max]
    return smiles

def build_vocab(smiles_list):
    chars = set()
    for s in smiles_list:
        for ch in s:
            chars.add(ch)
    return SmilesVocab(chars)