
# ============================================================
# HSRIS - Part 2: Sparse Keyword Retrieval (TF-IDF / BoW)
# ============================================================

import re, math
import torch
import numpy as np
import pandas as pd
from collections import Counter

# ── CELL 6: Custom Tokenizer ─────────────────────────────────
# Simple tokenizer: lowercase → strip punctuation → split

def tokenize(text: str):
    """
    Lowercase the text, remove all non-alpha characters,
    and return a list of tokens (words).
    """
    text   = text.lower()
    text   = re.sub(r"[^a-z\s]", " ", text)   # keep only letters & spaces
    tokens = text.split()
    return tokens

# Quick test
sample = "Hello! This is a Test: ticket #123."
print("Tokens:", tokenize(sample))

# ── CELL 7: Build corpus & vocabulary (top-5000) ─────────────
# Combine Ticket Description + Subject into one text field

df["combined_text"] = (
    df["Ticket Description"].fillna("") + " " + df["Ticket Subject"].fillna("")
)

# Tokenise every document
tokenized_corpus = [tokenize(doc) for doc in df["combined_text"]]

# Count all tokens across corpus
all_tokens  = [tok for doc in tokenized_corpus for tok in doc]
freq_count  = Counter(all_tokens)
VOCAB_SIZE  = 5000
top_tokens  = [tok for tok, _ in freq_count.most_common(VOCAB_SIZE)]

# Build word → index and index → word mappings
word2idx = {w: i for i, w in enumerate(top_tokens)}
idx2word = {i: w for w, i in word2idx.items()}
print(f"Vocabulary size: {len(word2idx)}")
print("Sample vocab:", top_tokens[:10])

# ── CELL 8: Bag-of-Words (Term Frequency) ────────────────────
def build_bow(tokenized_docs, vocab):
    """
    Build a Bag-of-Words (raw term frequency) matrix.
    Returns dense numpy array of shape (N, |vocab|).
    """
    N   = len(tokenized_docs)
    V   = len(vocab)
    bow = np.zeros((N, V), dtype=np.float32)
    for i, doc in enumerate(tokenized_docs):
        for tok in doc:
            j = vocab.get(tok)
            if j is not None:
                bow[i, j] += 1.0
    return bow

bow_matrix = build_bow(tokenized_corpus, word2idx)
print("BoW shape:", bow_matrix.shape)    # (N, 5000)

# ── CELL 9: N-Gram extraction (bigrams & trigrams) ────────────
def extract_ngrams(tokens, n=2):
    """
    Extract n-grams from a token list using a sliding window.
    Returns a list of n-gram tuples.
    """
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

# Example
sample_tokens = tokenize("customer billing issue urgent help")
print("Bigrams :", extract_ngrams(sample_tokens, 2))
print("Trigrams:", extract_ngrams(sample_tokens, 3))

# Build bigram vocabulary (top-3000 bigrams)
all_bigrams   = [bg for doc in tokenized_corpus for bg in extract_ngrams(doc, 2)]
bigram_freq   = Counter(all_bigrams)
top_bigrams   = [bg for bg, _ in bigram_freq.most_common(3000)]
bigram2idx    = {bg: i for i, bg in enumerate(top_bigrams)}
print(f"Bigram vocab size: {len(bigram2idx)}")

# ── CELL 10: TF-IDF from scratch ─────────────────────────────
# 
#  TF(t,d)  = count(t in d) / len(d)          [normalised term freq]
#  IDF(t)   = log((N + 1) / (df(t) + 1)) + 1  [smoothed inverse doc freq]
#  TFIDF    = TF × IDF

def compute_tfidf(tokenized_docs, vocab, use_sparse=True):
    """
    Compute TF-IDF matrix.
    tokenized_docs : list of token lists
    vocab          : dict {word: col_index}
    use_sparse     : if True return torch sparse COO tensor
    Returns:
        tfidf_matrix  – dense numpy (N, V) or sparse torch tensor
        idf_vector    – numpy array (V,)
    """
    N  = len(tokenized_docs)
    V  = len(vocab)

    # ── Step 1: TF matrix (raw counts first, then normalise) ──
    tf = np.zeros((N, V), dtype=np.float32)
    for i, doc in enumerate(tokenized_docs):
        doc_len = max(len(doc), 1)
        for tok in doc:
            j = vocab.get(tok)
            if j is not None:
                tf[i, j] += 1.0
        tf[i] /= doc_len   # normalise by doc length

    # ── Step 2: Document frequency & IDF ─────────────────────
    df_vec = (tf > 0).sum(axis=0).astype(np.float32)  # how many docs contain token
    idf    = np.log((N + 1) / (df_vec + 1)) + 1.0     # smoothed IDF

    # ── Step 3: TF × IDF ─────────────────────────────────────
    tfidf_dense = tf * idf   # broadcast: (N,V) * (V,)

    if not use_sparse:
        return tfidf_dense, idf

    # ── Step 4: Convert to PyTorch sparse COO tensor ─────────
    # Sparse format stores only non-zero entries → memory efficient
    rows, cols  = np.nonzero(tfidf_dense)
    values      = tfidf_dense[rows, cols]

    indices = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    vals    = torch.tensor(values, dtype=torch.float32)
    sparse_tfidf = torch.sparse_coo_tensor(
        indices, vals, size=(N, V)
    ).coalesce()

    return sparse_tfidf, idf

print("Computing TF-IDF … (may take ~30s)")
tfidf_sparse, idf_vector = compute_tfidf(tokenized_corpus, word2idx, use_sparse=True)
print("TF-IDF sparse tensor shape:", tfidf_sparse.shape)
print("Non-zero elements         :", tfidf_sparse._nnz())

# Dense version for cosine similarity later
tfidf_dense_np, _ = compute_tfidf(tokenized_corpus, word2idx, use_sparse=False)
tfidf_dense_gpu   = torch.tensor(tfidf_dense_np, dtype=torch.float32).to(device)
print("TF-IDF dense tensor on GPU:", tfidf_dense_gpu.shape)

# Helper: vectorise a single query with the same TF-IDF weights
def vectorise_query_tfidf(query: str, vocab, idf_vec):
    """
    Convert a raw query string into a TF-IDF vector (shape: V).
    """
    tokens  = tokenize(query)
    V       = len(vocab)
    vec     = np.zeros(V, dtype=np.float32)
    doc_len = max(len(tokens), 1)
    for tok in tokens:
        j = vocab.get(tok)
        if j is not None:
            vec[j] += 1.0 / doc_len
    vec *= idf_vec
    return torch.tensor(vec, dtype=torch.float32).to(device)
