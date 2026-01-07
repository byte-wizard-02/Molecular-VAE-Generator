# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, latent_dim, pad_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.rnn = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x, lengths):
        emb = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h[-1]
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, latent_dim, pad_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.rnn = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, z, x, hidden=None):
        if hidden is None:
            hidden = self.latent_to_hidden(z).unsqueeze(0)
        emb = self.embedding(x)
        out, hidden = self.rnn(emb, hidden)
        logits = self.fc_out(out)
        return logits, hidden

class SmilesVAE(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden_dim=256, latent_dim=64, pad_idx=0):
        super().__init__()
        self.encoder = Encoder(vocab_size, emb_dim, hidden_dim, latent_dim, pad_idx)
        self.decoder = Decoder(vocab_size, emb_dim, hidden_dim, latent_dim, pad_idx)
        self.pad_idx = pad_idx

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, lengths):
        # x: [B, T]
        mu, logvar = self.encoder(x, lengths)
        z = self.reparameterize(mu, logvar)
        # teacher forcing: input is x[:, :-1], target is x[:, 1:]
        inp = x[:, :-1]
        target = x[:, 1:]
        logits, _ = self.decoder(z, inp)
        return logits, mu, logvar, target

    def sample(self, n_samples, max_len, bos_idx, device="cpu"):
        self.eval()
        with torch.no_grad():
            z = torch.randn(n_samples, self.encoder.fc_mu.out_features, device=device)
            hidden = self.decoder.latent_to_hidden(z).unsqueeze(0)
            inputs = torch.full((n_samples, 1), bos_idx, dtype=torch.long, device=device)
            sequences = []

            for _ in range(max_len):
                emb = self.decoder.embedding(inputs[:, -1:].contiguous())
                out, hidden = self.decoder.rnn(emb, hidden)
                logits = self.decoder.fc_out(out[:, -1, :])
                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
                inputs = torch.cat([inputs, next_tok], dim=1)
                sequences.append(next_tok)

            seq = torch.cat(sequences, dim=1)  # [B, T]
        return seq