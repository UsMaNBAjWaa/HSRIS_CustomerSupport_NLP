
# ============================================================
# HSRIS - Part 1: Setup, Data Loading & Encoders
# Hybrid Semantic Retrieval & Intelligence System
# Platform: Kaggle Notebook | GPU: Tesla T4 x2
# ============================================================

# ── CELL 1: Install / imports ────────────────────────────────
import re
import torch
import numpy as np
import pandas as pd
from collections import Counter

# Check GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device : {device}")
print(f"GPU count    : {torch.cuda.device_count()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

# ── CELL 2: Load Dataset ─────────────────────────────────────
# Upload the CSV to your Kaggle input folder first.
# Path on Kaggle: /kaggle/input/<dataset-name>/customer_support_tickets.csv
CSV_PATH = "/kaggle/input/customer-support-ticket-dataset/customer_support_tickets.csv"

df = pd.read_csv(CSV_PATH)
print("Shape:", df.shape)
print(df.head(3))

# ── CELL 3: Select & clean required columns ──────────────────
REQUIRED = [
    "Ticket Description",
    "Ticket Subject",
    "Ticket Priority",
    "Ticket Type",
    "Ticket Channel",
]
df = df[REQUIRED].dropna().reset_index(drop=True)
print(f"Clean rows: {len(df)}")
print(df["Ticket Priority"].value_counts())
print(df["Ticket Channel"].value_counts())

# ============================================================
# PART 1 – ENCODERS
# ============================================================

# ── CELL 4: Label Encoder for Ticket Priority ────────────────
# We map Low→0, Medium→1, High→2 manually (no sklearn).

PRIORITY_MAP = {"Low": 0, "Medium": 1, "High": 2}

def label_encode_priority(series, mapping=PRIORITY_MAP, default=-1):
    """
    Encode a pandas Series of priority strings to integers.
    Unknown values receive `default` (-1).
    """
    return series.map(lambda x: mapping.get(x, default)).values  # numpy array

priority_labels = label_encode_priority(df["Ticket Priority"])
print("Priority label sample:", priority_labels[:10])
# Convert to torch tensor for GPU use
priority_tensor = torch.tensor(priority_labels, dtype=torch.long).to(device)
print("Priority tensor (GPU):", priority_tensor[:5])

# ── CELL 5: One-Hot Encoder for Ticket Channel ───────────────
# Build vocabulary from unique channel values.

channels      = df["Ticket Channel"].unique().tolist()
channel2idx   = {ch: i for i, ch in enumerate(channels)}
vocab_size_ch = len(channels)
print(f"Channel classes ({vocab_size_ch}): {channels}")

def one_hot_encode(series, vocab):
    """
    series : pandas Series of category strings
    vocab  : dict {category: index}
    Returns a float32 torch.Tensor of shape (N, len(vocab))
    Unseen categories → all-zero row (safe handling).
    """
    n   = len(series)
    v   = len(vocab)
    mat = torch.zeros(n, v, dtype=torch.float32)
    for row_idx, val in enumerate(series):
        col_idx = vocab.get(val, None)      # None for unseen
        if col_idx is not None:
            mat[row_idx, col_idx] = 1.0
    return mat

channel_ohe = one_hot_encode(df["Ticket Channel"], channel2idx)
print("One-hot shape:", channel_ohe.shape)          # (N, num_channels)
print("Row sample   :", channel_ohe[0])

# Move to GPU
channel_ohe_gpu = channel_ohe.to(device)
print("OHE on GPU:", channel_ohe_gpu.device)
