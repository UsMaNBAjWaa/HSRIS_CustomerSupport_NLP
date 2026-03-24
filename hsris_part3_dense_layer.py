
# ============================================================
# HSRIS - Part 3: Dense Semantic Layer (GloVe Embeddings)
# ============================================================

import re, math
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from collections import Counter

# ── CELL 11: Load GloVe 300-d embeddings ─────────────────────
# Download: https://nlp.stanford.edu/data/glove.6B.zip
# On Kaggle add dataset "glove-global-vectors-for-word-representation"
GLOVE_PATH = "/kaggle/input/glove-global-vectors-for-word-representation/glove.6B.300d.txt"
EMBED_DIM  = 300

print("Loading GloVe … (may take ~1 min)")
glove_vocab  = {}   # word → numpy vector
with open(GLOVE_PATH, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.rstrip().split(" ")
        word  = parts[0]
        vec   = np.array(parts[1:], dtype=np.float32)
        glove_vocab[word] = vec

print(f"GloVe words loaded: {len(glove_vocab)}")

# ── CELL 12: Build embedding matrix aligned with our vocab ───
# Words in our 5000-token vocab that exist in GloVe → copy vector.
# OOV words → zero vector (or random; here we use zeros = <UNK>).

VOCAB_SIZE_G = len(word2idx) + 1          # +1 for <UNK> at index 0
UNK_IDX      = 0

embed_matrix = np.zeros((VOCAB_SIZE_G, EMBED_DIM), dtype=np.float32)  # row-0 = <UNK>

oov_count = 0
for word, idx in word2idx.items():
    # word2idx is 0-based; shift by 1 to reserve 0 for <UNK>
    if word in glove_vocab:
        embed_matrix[idx + 1] = glove_vocab[word]
    else:
        oov_count += 1          # leave as zeros

print(f"OOV words  : {oov_count}")
print(f"Coverage   : {100*(len(word2idx)-oov_count)/len(word2idx):.1f}%")

# ── CELL 13: Create torch.nn.Embedding layer ──────────────────
embedding_layer = nn.Embedding(
    num_embeddings=VOCAB_SIZE_G,
    embedding_dim=EMBED_DIM,
    padding_idx=UNK_IDX            # <UNK> gradient = 0
)
# Load pre-trained weights (freeze so they don't change)
embedding_layer.weight = nn.Parameter(
    torch.tensor(embed_matrix, dtype=torch.float32),
    requires_grad=False            # frozen / non-trainable
)
embedding_layer = embedding_layer.to(device)
print("Embedding layer:", embedding_layer)

# ── CELL 14: TF-IDF Weighted Sentence Embeddings ─────────────
# For each document:
#   1. Look up GloVe vector for every token
#   2. Weight each vector by its TF-IDF score
#   3. Average the weighted vectors
# This is called SIF-inspired embedding (simple but effective).

def sentence_embedding_tfidf_weighted(
    tokenized_doc, vocab, idf_vec, emb_layer, embed_dim=300
):
    """
    Compute a single sentence embedding using TF-IDF weighting.

    tokenized_doc : list of tokens
    vocab         : word2idx dict (0-based, we shift by +1 inside)
    idf_vec       : numpy array (V,)
    emb_layer     : nn.Embedding on device
    """
    if len(tokenized_doc) == 0:
        return torch.zeros(embed_dim, device=device)

    # Count tokens
    tok_counter = Counter(tokenized_doc)
    doc_len     = max(len(tokenized_doc), 1)

    weighted_sum = torch.zeros(embed_dim, device=device)
    total_weight = 0.0

    for tok, cnt in tok_counter.items():
        j = vocab.get(tok, None)
        if j is None:
            continue
        tf     = cnt / doc_len
        idf    = float(idf_vec[j])
        weight = tf * idf
        if weight == 0:
            continue
        # Lookup: index in embedding = j+1 (0 reserved for UNK)
        idx_t  = torch.tensor([j + 1], dtype=torch.long, device=device)
        vec    = emb_layer(idx_t).squeeze(0)         # (300,)
        weighted_sum += weight * vec
        total_weight  += weight

    if total_weight > 0:
        weighted_sum /= total_weight
    return weighted_sum   # (embed_dim,)

# ── CELL 15: Build full GloVe embedding matrix for corpus ────
print("Building sentence embeddings … (may take ~2 min)")
N             = len(tokenized_corpus)
glove_matrix  = torch.zeros(N, EMBED_DIM, dtype=torch.float32, device=device)

with torch.no_grad():
    for i, doc_tokens in enumerate(tokenized_corpus):
        glove_matrix[i] = sentence_embedding_tfidf_weighted(
            doc_tokens, word2idx, idf_vector, embedding_layer
        )
        if (i + 1) % 1000 == 0:
            print(f"  Processed {i+1}/{N}")

print("GloVe sentence matrix shape:", glove_matrix.shape)  # (N, 300)

# ── CELL 16: Cosine Similarity using PyTorch ─────────────────
def cosine_similarity_matrix(query_vec, corpus_matrix):
    """
    Compute cosine similarity between a query vector and all
    rows of corpus_matrix.

    query_vec      : (D,)  on device
    corpus_matrix  : (N, D) on device
    Returns        : (N,)  similarity scores
    """
    # Normalise
    q_norm  = query_vec  / (query_vec.norm()  + 1e-8)
    c_norms = corpus_matrix / (corpus_matrix.norm(dim=1, keepdim=True) + 1e-8)
    sims    = (c_norms @ q_norm)          # (N,)
    return sims

def query_glove_embedding(query: str, vocab, idf_vec, emb_layer):
    """Embed a raw query string using TF-IDF-weighted GloVe."""
    tokens = tokenize(query)
    return sentence_embedding_tfidf_weighted(tokens, vocab, idf_vec, emb_layer)

# Quick sanity check
test_q_emb  = query_glove_embedding("billing problem invoice", word2idx, idf_vector, embedding_layer)
test_sims   = cosine_similarity_matrix(test_q_emb, glove_matrix)
top5_glove  = torch.topk(test_sims, 5).indices.cpu().numpy()
print("Top-5 GloVe matches for 'billing problem invoice':")
for rank, idx in enumerate(top5_glove, 1):
    print(f"  {rank}. [{idx}] {df['Ticket Subject'].iloc[idx]}")
