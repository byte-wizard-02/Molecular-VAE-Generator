# 🧪 Molecular VAE Generator

Streamlit VAE for generating drug-like molecules (Pharma AI/ML project)

## Quick Start
conda create -c conda-forge -n rdkit rdkit python=3.10
conda activate rdkit
pip install torch streamlit pandas numpy tqdm

python train.py --data data/smiles.txt --epochs 20
streamlit run app.py

## Files
- app.py     - UI
- model.py   - VAE model  
- train.py   - Training
- data/      - SMILES datasets

## Features
- PyTorch GRU-VAE (64-dim latent)
- RDKit molecule visualization
- SMILES validity checking
- Interactive Streamlit dashboard

## Results (after 50 epochs)
Valid SMILES: 65-85%
Live demo: localhost:8501

ML Engineer | Pharma AI Portfolio Project
