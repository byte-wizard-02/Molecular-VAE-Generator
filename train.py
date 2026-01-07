# train.py
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import load_smiles, build_vocab, SmilesDataset, collate_fn
from model import SmilesVAE

def kl_divergence(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)

def train(
    data_path="data/smiles.txt",
    max_len=64,
    batch_size=128,
    lr=1e-3,
    epochs=10,
    beta_kl=0.1,
    save_dir="saved_models",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    smiles = load_smiles(data_path)
    vocab = build_vocab(smiles)
    os.makedirs(save_dir, exist_ok=True)
    vocab.save(os.path.join(save_dir, "vocab.json"))

    dataset = SmilesDataset(smiles, vocab, max_len=max_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    model = SmilesVAE(vocab_size=len(vocab.tokens), latent_dim=64, pad_idx=vocab.pad_idx).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_rec = 0.0
        total_kl = 0.0

        for x, lengths in tqdm(loader, desc=f"Epoch {epoch}/{epochs}"):
            x = x.to(device)
            lengths = lengths.to(device)

            logits, mu, logvar, target = model(x, lengths)
            # flatten for CE
            rec_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                target.reshape(-1),
                ignore_index=vocab.pad_idx,
            )

            kl = kl_divergence(mu, logvar).mean()
            loss = rec_loss + beta_kl * kl

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_rec += rec_loss.item()
            total_kl += kl.item()

        print(
            f"Epoch {epoch}: loss={total_loss/len(loader):.4f} "
            f"rec={total_rec/len(loader):.4f} kl={total_kl/len(loader):.4f}"
        )

        torch.save(model.state_dict(), os.path.join(save_dir, f"vae_epoch{epoch}.pt"))

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/smiles.txt")
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--beta_kl", type=float, default=0.1)
    parser.add_argument("--save_dir", type=str, default="saved_models")
    args = parser.parse_args()

    train(
        data_path=args.data,
        max_len=args.max_len,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        beta_kl=args.beta_kl,
        save_dir=args.save_dir,
    )