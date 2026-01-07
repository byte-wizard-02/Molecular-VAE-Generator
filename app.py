# app.py
import os
import torch
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw

from vocab import SmilesVocab
from model import SmilesVAE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_vocab(model_dir):
    from vocab import SmilesVocab
    return SmilesVocab.load(os.path.join(model_dir, "vocab.json"))

def load_model(model_dir, ckpt_name):
    vocab = load_vocab(model_dir)
    model = SmilesVAE(vocab_size=len(vocab.tokens), latent_dim=64, pad_idx=vocab.pad_idx)
    state = torch.load(os.path.join(model_dir, ckpt_name), map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model, vocab

def smiles_to_image(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Draw.MolToImage(mol, size=(250, 250))

def main():
    st.title("Molecular VAE Generator")

    model_dir = "saved_models"
    st.sidebar.header("Model settings")

    ckpts = [f for f in os.listdir(model_dir) if f.endswith(".pt")] if os.path.exists(model_dir) else []
    if not ckpts:
        st.warning("No trained models found in saved_models/. Train first using train.py.")
        return

    ckpt_name = st.sidebar.selectbox("Checkpoint", ckpts)
    max_len = st.sidebar.number_input("Max SMILES length", min_value=16, max_value=128, value=64, step=4)
    n_samples = st.sidebar.number_input("Number of molecules", min_value=1, max_value=50, value=8, step=1)

    if "model" not in st.session_state or st.session_state.get("ckpt_name") != ckpt_name:
        st.session_state["model"], st.session_state["vocab"] = load_model(model_dir, ckpt_name)
        st.session_state["ckpt_name"] = ckpt_name

    model = st.session_state["model"]
    vocab = st.session_state["vocab"]

    if st.button("Generate molecules"):
        with st.spinner("Sampling from latent space..."):
            seq = model.sample(n_samples=int(n_samples), max_len=int(max_len), bos_idx=vocab.bos_idx, device=DEVICE)
            seq = seq.cpu().numpy()
            smiles_list = [vocab.decode(ids) for ids in seq]

        st.subheader("Generated SMILES")
        for i, smi in enumerate(smiles_list):
            st.write(f"{i+1}. `{smi}`")
            img = smiles_to_image(smi)
            if img is not None:
                st.image(img)
            else:
                st.write("Invalid SMILES (cannot render).")

if __name__ == "__main__":
    main()