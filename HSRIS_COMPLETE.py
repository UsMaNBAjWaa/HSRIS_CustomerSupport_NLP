# ==============================================================
# HYBRID SEMANTIC RETRIEVAL & INTELLIGENCE SYSTEM (HSRIS)
# Complete Single-File Kaggle Notebook
# Platform : Kaggle | GPU: Tesla T4 x2
# Libraries: PyTorch, NumPy, Pandas, Regex, Gradio
# ==============================================================

# ── CELL 1 : Install Gradio (run this first) ──────────────────
# !pip install -q gradio

# ── CELL 2 : Imports & GPU setup ──────────────────────────────
import re
import math
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from collections import Counter

# Detect GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device      : {device}")
print(f"GPU count   : {torch.cuda.device_count()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}  : {torch.cuda.get_device_name(i)}")

# ── CELL 3 : Load & clean dataset ─────────────────────────────
# Kaggle path — adjust the folder name if yours differs
CSV_PATH = "/kaggle/input/datasets/suraj520/customer-support-ticket-dataset/customer_support_tickets.csv"

df = pd.read_csv(CSV_PATH)
print("Raw shape:", df.shape)

REQUIRED = ["Ticket Description", "Ticket Subject",
            "Ticket Priority",    "Ticket Type", "Ticket Channel"]
df = df[REQUIRED].dropna().reset_index(drop=True)
print("Clean rows:", len(df))
print(df["Ticket Priority"].value_counts())
print(df["Ticket Channel"].value_counts())

# ── CELL 4 : Combined text field ──────────────────────────────
df["combined_text"] = (
    df["Ticket Description"].fillna("") + " " +
    df["Ticket Subject"].fillna("")
)

# ==============================================================
# PART 1 – ENCODERS (from scratch, no sklearn)
# ==============================================================

# ── CELL 5 : Label Encoder — Ticket Priority ──────────────────
# Low → 0 | Medium → 1 | High → 2 | Unknown → -1
PRIORITY_MAP = {"Low": 0, "Medium": 1, "High": 2}

def label_encode(series, mapping, default=-1):
    """Map a Series of strings to integers using `mapping`."""
    return np.array([mapping.get(v, default) for v in series], dtype=np.int64)

priority_labels = label_encode(df["Ticket Priority"], PRIORITY_MAP)
priority_tensor = torch.tensor(priority_labels, dtype=torch.long).to(device)
print("Priority sample:", priority_labels[:8])

# ── CELL 6 : One-Hot Encoder — Ticket Channel ─────────────────
channels    = df["Ticket Channel"].unique().tolist()
channel2idx = {ch: i for i, ch in enumerate(channels)}
print(f"Channel classes ({len(channels)}): {channels}")

def one_hot_encode(series, vocab):
    """
    Encode a Series of categories into a float32 OHE matrix.
    Unseen categories produce all-zero rows (safe).
    """
    N   = len(series)
    V   = len(vocab)
    mat = torch.zeros(N, V, dtype=torch.float32)
    for row, val in enumerate(series):
        col = vocab.get(val)
        if col is not None:
            mat[row, col] = 1.0
    return mat

channel_ohe     = one_hot_encode(df["Ticket Channel"], channel2idx)
channel_ohe_gpu = channel_ohe.to(device)
print("OHE shape:", channel_ohe.shape)

# ==============================================================
# PART 2 – SPARSE KEYWORD RETRIEVAL
# ==============================================================

# ── CELL 7 : Tokeniser ────────────────────────────────────────
def tokenize(text: str):
    """Lowercase → remove punctuation → split on whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return text.split()

print("Test tokenise:", tokenize("Hello! Issue #99 with billing."))

# ── CELL 8 : Build vocabulary (top-5000 tokens) ───────────────
print("Tokenising corpus …")
tokenized_corpus = [tokenize(doc) for doc in df["combined_text"]]

all_tokens = [t for doc in tokenized_corpus for t in doc]
freq_count = Counter(all_tokens)
VOCAB_SIZE  = 5000
top_tokens  = [w for w, _ in freq_count.most_common(VOCAB_SIZE)]

word2idx = {w: i for i, w in enumerate(top_tokens)}
idx2word = {i: w for w, i in word2idx.items()}
print(f"Vocab size: {len(word2idx)}")
print("Top-10 words:", top_tokens[:10])

# ── CELL 9 : Bag-of-Words (Term Frequency) ────────────────────
def build_bow(tokenized_docs, vocab):
    """Raw term-frequency matrix, shape (N, |vocab|)."""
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
print("BoW shape:", bow_matrix.shape)

# ── CELL 10 : N-Grams (bigrams & trigrams) ────────────────────
def extract_ngrams(tokens, n=2):
    """Sliding-window n-gram extractor."""
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

# Build a top-3000 bigram vocabulary
all_bigrams = [bg for doc in tokenized_corpus for bg in extract_ngrams(doc, 2)]
top_bigrams = [bg for bg, _ in Counter(all_bigrams).most_common(3000)]
bigram2idx  = {bg: i for i, bg in enumerate(top_bigrams)}
print(f"Bigram vocab: {len(bigram2idx)}")
print("Sample bigrams:", top_bigrams[:5])

# ── CELL 11 : TF-IDF from scratch (sparse tensors) ────────────
#
#   TF(t,d)  = count(t,d) / len(d)
#   IDF(t)   = log((N+1)/(df(t)+1)) + 1     ← smoothed
#   TF-IDF   = TF × IDF
#
def compute_tfidf(tokenized_docs, vocab):
    """
    Returns:
        tfidf_dense : numpy array  (N, V)
        idf_vector  : numpy array  (V,)
        sparse_tensor: torch sparse COO (N, V)  — memory-efficient
    """
    N = len(tokenized_docs)
    V = len(vocab)

    # Step 1 – TF
    tf = np.zeros((N, V), dtype=np.float32)
    for i, doc in enumerate(tokenized_docs):
        doc_len = max(len(doc), 1)
        for tok in doc:
            j = vocab.get(tok)
            if j is not None:
                tf[i, j] += 1.0 / doc_len

    # Step 2 – IDF
    df_vec = (tf > 0).sum(axis=0).astype(np.float32)
    idf    = np.log((N + 1) / (df_vec + 1)) + 1.0

    # Step 3 – TF × IDF
    tfidf = tf * idf   # broadcast (N,V)*(V,) → (N,V)

    # Step 4 – Sparse COO tensor
    rows, cols = np.nonzero(tfidf)
    vals       = tfidf[rows, cols]
    indices    = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    values     = torch.tensor(vals, dtype=torch.float32)
    sparse_t   = torch.sparse_coo_tensor(indices, values, size=(N, V)).coalesce()

    return tfidf, idf, sparse_t

print("Computing TF-IDF … (≈30 s)")
tfidf_dense_np, idf_vector, tfidf_sparse = compute_tfidf(tokenized_corpus, word2idx)
tfidf_dense_gpu = torch.tensor(tfidf_dense_np, dtype=torch.float32).to(device)
print("TF-IDF dense GPU shape:", tfidf_dense_gpu.shape)
print("Sparse nnz:", tfidf_sparse._nnz())

# Helper – vectorise a query string with saved IDF weights
def vectorise_query_tfidf(query: str, vocab, idf_vec):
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

# ==============================================================
# PART 3 – DENSE SEMANTIC LAYER (GloVe Embeddings)
# ==============================================================

# ── CELL 12 : Load GloVe 300-d ────────────────────────────────
# Add dataset on Kaggle: "glove-global-vectors-for-word-representation"
GLOVE_PATH = "/kaggle/input/datasets/thanakomsn/glove6b300dtxt/glove.6B.300d.txt"
EMBED_DIM  = 300

print("Loading GloVe … (≈1 min)")
glove_vocab = {}
with open(GLOVE_PATH, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.rstrip().split(" ")
        glove_vocab[parts[0]] = np.array(parts[1:], dtype=np.float32)
print(f"GloVe words: {len(glove_vocab)}")

# ── CELL 13 : Build embedding weight matrix ────────────────────
# Index 0 = <UNK> (zero vector).  word2idx is 0-based → shift +1.
VOCAB_SIZE_G = len(word2idx) + 1
UNK_IDX      = 0

embed_matrix = np.zeros((VOCAB_SIZE_G, EMBED_DIM), dtype=np.float32)
oov = 0
for word, idx in word2idx.items():
    if word in glove_vocab:
        embed_matrix[idx + 1] = glove_vocab[word]
    else:
        oov += 1
print(f"OOV: {oov}  |  Coverage: {100*(len(word2idx)-oov)/len(word2idx):.1f}%")

# ── CELL 14 : Create frozen nn.Embedding layer ────────────────
embedding_layer = nn.Embedding(
    num_embeddings = VOCAB_SIZE_G,
    embedding_dim  = EMBED_DIM,
    padding_idx    = UNK_IDX,             # <UNK> gradient = 0
)
embedding_layer.weight = nn.Parameter(
    torch.tensor(embed_matrix, dtype=torch.float32),
    requires_grad=False                   # frozen — don't update GloVe weights
)
embedding_layer = embedding_layer.to(device)
print("Embedding layer:", embedding_layer)

# ── CELL 15 : TF-IDF-weighted sentence embedding ──────────────
def sentence_embedding_tfidf_weighted(tokenized_doc, vocab, idf_vec,
                                       emb_layer, embed_dim=300):
    """
    For each token in the document:
      weight = TF(token) × IDF(token)
    Final vector = weighted average of GloVe vectors.
    Returns a tensor of shape (embed_dim,).
    """
    if not tokenized_doc:
        return torch.zeros(embed_dim, device=device)

    tok_counter  = Counter(tokenized_doc)
    doc_len      = max(len(tokenized_doc), 1)
    weighted_sum = torch.zeros(embed_dim, device=device)
    total_weight = 0.0

    for tok, cnt in tok_counter.items():
        j = vocab.get(tok)
        if j is None:
            continue
        weight = (cnt / doc_len) * float(idf_vec[j])
        if weight == 0:
            continue
        idx_t         = torch.tensor([j + 1], dtype=torch.long, device=device)
        vec           = emb_layer(idx_t).squeeze(0)   # (300,)
        weighted_sum += weight * vec
        total_weight += weight

    if total_weight > 0:
        weighted_sum /= total_weight
    return weighted_sum

# Helper – embed a raw query string
def query_glove_embedding(query, vocab, idf_vec, emb_layer):
    return sentence_embedding_tfidf_weighted(
        tokenize(query), vocab, idf_vec, emb_layer
    )

# ── CELL 16 : Build GloVe matrix for the full corpus ──────────
print("Building sentence embeddings … (≈2 min)")
N            = len(tokenized_corpus)
glove_matrix = torch.zeros(N, EMBED_DIM, dtype=torch.float32, device=device)

with torch.no_grad():
    for i, doc_tokens in enumerate(tokenized_corpus):
        glove_matrix[i] = sentence_embedding_tfidf_weighted(
            doc_tokens, word2idx, idf_vector, embedding_layer
        )
        if (i + 1) % 1000 == 0:
            print(f"  {i+1}/{N}")

print("GloVe matrix shape:", glove_matrix.shape)

# ── CELL 17 : Cosine similarity ───────────────────────────────
def cosine_similarity_matrix(query_vec, corpus_matrix):
    """
    Compute cosine similarity between query_vec (D,)
    and every row of corpus_matrix (N, D).
    Returns similarity scores (N,) on the same device.
    """
    q_norm  = query_vec  / (query_vec.norm()  + 1e-8)
    c_norms = corpus_matrix / (corpus_matrix.norm(dim=1, keepdim=True) + 1e-8)
    return c_norms @ q_norm    # (N,)

# ==============================================================
# TASK 1 – FULL PIPELINE SANITY CHECK
# ==============================================================

# ── CELL 18 : Verify all representations are aligned ──────────
print("\n=== PIPELINE SANITY CHECK ===")
print(f"Dataset rows            : {len(df)}")
print(f"TF-IDF dense GPU shape  : {tfidf_dense_gpu.shape}")
print(f"GloVe matrix GPU shape  : {glove_matrix.shape}")
print(f"One-Hot OHE GPU shape   : {channel_ohe_gpu.shape}")
print(f"Priority labels shape   : {priority_labels.shape}")
assert tfidf_dense_gpu.shape[0] == len(df)
assert glove_matrix.shape[0]    == len(df)
assert channel_ohe_gpu.shape[0] == len(df)
print("✓ All representations correctly aligned on row index.")

# ==============================================================
# TASK 2 – HYBRID SEARCH
# Final Score = α × TF-IDF + (1-α) × GloVe    (default α=0.4)
# ==============================================================

# ── CELL 19 : Hybrid search function ──────────────────────────
def hybrid_search(query, tfidf_corpus, glove_corpus,
                  vocab, idf_vec, emb_layer,
                  alpha=0.4, top_k=5):
    """
    Retrieve top-k tickets using hybrid TF-IDF + GloVe scoring.

    Returns dict with keys: 'hybrid', 'tfidf_only', 'glove_only'
    Each value is a list of (rank, row_index, score) tuples.
    """
    # TF-IDF branch
    q_tfidf    = vectorise_query_tfidf(query, vocab, idf_vec)
    tfidf_sims = cosine_similarity_matrix(q_tfidf, tfidf_corpus)

    # GloVe branch
    q_glove   = query_glove_embedding(query, vocab, idf_vec, emb_layer)
    glove_sims = cosine_similarity_matrix(q_glove, glove_corpus)

    # Combine
    hybrid_sims = alpha * tfidf_sims + (1 - alpha) * glove_sims

    def top_results(sims, k):
        tk     = torch.topk(sims, k)
        idxs   = tk.indices.cpu().numpy()
        scores = tk.values.cpu().numpy()
        return [(r+1, int(i), float(s)) for r, (i, s) in enumerate(zip(idxs, scores))]

    return {
        "hybrid"    : top_results(hybrid_sims, top_k),
        "tfidf_only": top_results(tfidf_sims,  top_k),
        "glove_only": top_results(glove_sims,  top_k),
    }

# ── CELL 20 : Demo search ─────────────────────────────────────
DEMO_QUERY = "my payment is failing and I need a refund urgently"
print(f"\nDemo Query: '{DEMO_QUERY}'\n")

results = hybrid_search(
    DEMO_QUERY, tfidf_dense_gpu, glove_matrix,
    word2idx, idf_vector, embedding_layer, alpha=0.4
)

for label, key in [("HYBRID (α=0.4)", "hybrid"),
                   ("TF-IDF ONLY",    "tfidf_only"),
                   ("GloVe ONLY",     "glove_only")]:
    print(f"─── {label} ───")
    for rank, idx, score in results[key]:
        print(f"  {rank}. score={score:.4f}  |  {df['Ticket Subject'].iloc[idx]}")
    print()

# ==============================================================
# TASK 3 – DUAL GPU OPTIMISATION
# ==============================================================

# ── CELL 21 : Wrap model in DataParallel ──────────────────────
class EmbeddingModel(nn.Module):
    """Thin nn.Module so DataParallel can split across GPUs."""
    def __init__(self, emb_layer):
        super().__init__()
        self.emb = emb_layer
    def forward(self, indices):
        return self.emb(indices)    # (B, seq_len, D)

if torch.cuda.device_count() >= 2:
    emb_model = nn.DataParallel(EmbeddingModel(embedding_layer))
    print(f"DataParallel across {torch.cuda.device_count()} GPUs ✓")
else:
    emb_model = EmbeddingModel(embedding_layer)
    print("Running on single GPU / CPU.")
emb_model = emb_model.to(device)

# ── CELL 22 : Batch 100 queries ───────────────────────────────
def process_batch_queries(query_list, batch_size=100):
    all_results = []
    for i in range(0, len(query_list), batch_size):
        batch = query_list[i : i + batch_size]
        for q in batch:
            r = hybrid_search(q, tfidf_dense_gpu, glove_matrix,
                              word2idx, idf_vector, embedding_layer)
            all_results.append(r)
        print(f"  Processed {min(i+batch_size, len(query_list))}/{len(query_list)}")
    return all_results

sample_queries = df["Ticket Subject"].sample(100, random_state=42).tolist()
print("\nBatch processing 100 queries …")
batch_results  = process_batch_queries(sample_queries)
print(f"Done. {len(batch_results)} results returned.")

# ==============================================================
# VISUALISATION – Side-by-Side TF-IDF vs GloVe
# ==============================================================

# ── CELL 23 : Comparison table ────────────────────────────────
def compare_table(query, res_dict, df_src, top=5):
    """Print a side-by-side DataFrame: TF-IDF vs GloVe results."""
    rows = []
    for r in range(top):
        _, ti, ts = res_dict["tfidf_only"][r]
        _, gi, gs = res_dict["glove_only"][r]
        rows.append({
            "Rank"          : r + 1,
            "TF-IDF Subject": df_src["Ticket Subject"].iloc[ti],
            "TF-IDF Score"  : round(ts, 4),
            "GloVe Subject" : df_src["Ticket Subject"].iloc[gi],
            "GloVe Score"   : round(gs, 4),
        })
    tbl = pd.DataFrame(rows).set_index("Rank")
    print(f"\n{'─'*80}\nQuery: {query}\n{'─'*80}")
    print(tbl.to_string())
    return tbl

compare_table(DEMO_QUERY, results, df)

# ==============================================================
# EVALUATION – Precision@5
# ==============================================================

# ── CELL 24 : Precision@k ─────────────────────────────────────
def precision_at_k(query_idx, result_indices, label_col, k=5):
    """Relevant = same Ticket Type. p@k = hits / k."""
    true_label = label_col.iloc[query_idx]
    hits = sum(1 for i in result_indices[:k]
               if label_col.iloc[i] == true_label)
    return hits / k

# Evaluate on every 10th ticket (50 total)
eval_indices             = list(range(0, 500, 10))
p5_tfidf, p5_glove, p5_hybrid = [], [], []

print("\nRunning Precision@5 …")
for qi in eval_indices:
    res = hybrid_search(
        df["combined_text"].iloc[qi],
        tfidf_dense_gpu, glove_matrix,
        word2idx, idf_vector, embedding_layer,
        alpha=0.4, top_k=6
    )
    def rm_self(lst, qi):
        return [i for _, i, _ in lst if i != qi][:5]

    p5_tfidf.append( precision_at_k(qi, rm_self(res["tfidf_only"], qi), df["Ticket Type"]))
    p5_glove.append( precision_at_k(qi, rm_self(res["glove_only"],  qi), df["Ticket Type"]))
    p5_hybrid.append(precision_at_k(qi, rm_self(res["hybrid"],      qi), df["Ticket Type"]))

print(f"\nPrecision@5 over {len(eval_indices)} queries:")
print(f"  TF-IDF : {np.mean(p5_tfidf):.4f}")
print(f"  GloVe  : {np.mean(p5_glove):.4f}")
print(f"  Hybrid : {np.mean(p5_hybrid):.4f}")

# ── CELL 25 : 5 examples where GloVe beats TF-IDF ────────────
print("\n=== Cases Where GloVe Outperforms TF-IDF ===")
wins = sorted(
    [(eval_indices[j], p5_glove[j] - p5_tfidf[j])
     for j in range(len(eval_indices)) if p5_glove[j] > p5_tfidf[j]],
    key=lambda x: -x[1]
)
for n, (qi, delta) in enumerate(wins[:5], 1):
    res = hybrid_search(
        df["combined_text"].iloc[qi],
        tfidf_dense_gpu, glove_matrix,
        word2idx, idf_vector, embedding_layer,
        alpha=0.4, top_k=6
    )
    ti3 = [i for _, i, _ in res["tfidf_only"] if i != qi][:3]
    gi3 = [i for _, i, _ in res["glove_only"]  if i != qi][:3]
    print(f"\nCase {n} | Row {qi} | GloVe gain = +{delta:.2f}")
    print(f"  Query      : {df['Ticket Subject'].iloc[qi]}")
    print(f"  TF-IDF top3: {[df['Ticket Subject'].iloc[i] for i in ti3]}")
    print(f"  GloVe  top3: {[df['Ticket Subject'].iloc[i] for i in gi3]}")


# ==============================================================
# DELIVERABLE 2 – TRAINING LOG: Execution Time vs Batch Size
# ==============================================================

# ── CELL 26 : Time the search across different batch sizes ────
import time
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

batch_sizes   = [1, 5, 10, 25, 50, 75, 100]
exec_times    = []

# Use fixed sample queries (at most 100)
_bench_queries = df["Ticket Subject"].sample(100, random_state=0).tolist()

print("Benchmarking query latency …")
for bs in batch_sizes:
    queries_to_run = _bench_queries[:bs]
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    for q in queries_to_run:
        hybrid_search(q, tfidf_dense_gpu, glove_matrix,
                      word2idx, idf_vector, embedding_layer,
                      alpha=0.4, top_k=5)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    elapsed = time.perf_counter() - t0
    exec_times.append(round(elapsed, 3))
    print(f"  Batch size {bs:>3} → {elapsed:.3f} s  ({elapsed/bs*1000:.1f} ms/query)")

# ── CELL 27 : Plot execution time vs batch size ───────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
fig.suptitle("Training Log: GPU Query Execution Time", fontsize=14, fontweight="bold")

# Left – total time
axes[0].plot(batch_sizes, exec_times, "o-", color="#4f8ef7", linewidth=2, markersize=7)
axes[0].fill_between(batch_sizes, exec_times, alpha=0.15, color="#4f8ef7")
axes[0].set_xlabel("Query Batch Size", fontsize=11)
axes[0].set_ylabel("Total Execution Time (s)", fontsize=11)
axes[0].set_title("Total Time vs Batch Size")
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].xaxis.set_major_locator(ticker.FixedLocator(batch_sizes))

# Right – per-query latency
per_query_ms = [t / bs * 1000 for t, bs in zip(exec_times, batch_sizes)]
axes[1].bar(batch_sizes, per_query_ms, color="#f4845f", width=4, edgecolor="white")
axes[1].set_xlabel("Query Batch Size", fontsize=11)
axes[1].set_ylabel("Latency per Query (ms)", fontsize=11)
axes[1].set_title("Per-Query Latency vs Batch Size")
axes[1].grid(True, linestyle="--", alpha=0.5, axis="y")
axes[1].xaxis.set_major_locator(ticker.FixedLocator(batch_sizes))

plt.tight_layout()
plt.savefig("execution_time_plot.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved → execution_time_plot.png")

# ==============================================================
# DELIVERABLE 3 & 4 – QUANTITATIVE EVALUATION: Precision@5 Report
# ==============================================================

# ── CELL 28 : Print formatted Precision@5 report ─────────────
# (p5_tfidf, p5_glove, p5_hybrid already computed above)

sep = "=" * 55
print(f"\n{sep}")
print("  PRECISION@5 EVALUATION REPORT")
print(f"  Queries evaluated : {len(eval_indices)}")
print(f"  Relevance label   : Ticket Type (same = relevant)")
print(sep)
print(f"  {'Method':<15} {'Mean P@5':>10}  {'Min':>7}  {'Max':>7}")
print(f"  {'-'*43}")
for name, scores in [("TF-IDF",  p5_tfidf),
                     ("GloVe",   p5_glove),
                     ("Hybrid",  p5_hybrid)]:
    print(f"  {name:<15} {np.mean(scores):>10.4f}  "
          f"{np.min(scores):>7.4f}  {np.max(scores):>7.4f}")
print(sep)

# Bar chart of Precision@5
methods = ["TF-IDF", "GloVe", "Hybrid"]
means   = [np.mean(p5_tfidf), np.mean(p5_glove), np.mean(p5_hybrid)]
colors  = ["#4f8ef7", "#f4845f", "#5bbf8e"]

fig2, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(methods, means, color=colors, edgecolor="white", width=0.45)
ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=11)
ax.set_ylim(0, min(1.0, max(means) * 1.35))
ax.set_ylabel("Mean Precision@5", fontsize=11)
ax.set_title("Precision@5 — TF-IDF vs GloVe vs Hybrid", fontsize=13, fontweight="bold")
ax.grid(True, axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("precision_at5_chart.png", dpi=150, bbox_inches="tight")
plt.show()
print("Chart saved → precision_at5_chart.png")

# ==============================================================
# DELIVERABLE 5 – QUALITATIVE: 5 Examples GloVe > TF-IDF
# ==============================================================

# ── CELL 29 : Display 5 qualitative GloVe-wins ───────────────
wins_sorted = sorted(
    [(eval_indices[j], p5_glove[j] - p5_tfidf[j])
     for j in range(len(eval_indices)) if p5_glove[j] > p5_tfidf[j]],
    key=lambda x: -x[1]
)

print("\n" + "=" * 70)
print("  DELIVERABLE 5 — 5 Qualitative Examples: GloVe Outperforms TF-IDF")
print("=" * 70)

for case_num, (qi, delta) in enumerate(wins_sorted[:5], 1):
    query_text = df["Ticket Subject"].iloc[qi]
    query_type = df["Ticket Type"].iloc[qi]

    res = hybrid_search(
        df["combined_text"].iloc[qi],
        tfidf_dense_gpu, glove_matrix,
        word2idx, idf_vector, embedding_layer,
        alpha=0.4, top_k=6
    )
    ti3 = [(i, df["Ticket Subject"].iloc[i], df["Ticket Type"].iloc[i])
           for _, i, _ in res["tfidf_only"] if i != qi][:3]
    gi3 = [(i, df["Ticket Subject"].iloc[i], df["Ticket Type"].iloc[i])
           for _, i, _ in res["glove_only"]  if i != qi][:3]

    tfidf_p5 = precision_at_k(qi, [i for i,_,_ in ti3], df["Ticket Type"], k=3)
    glove_p5 = precision_at_k(qi, [i for i,_,_ in gi3], df["Ticket Type"], k=3)

    print(f"\n┌─ Case {case_num}  (Row {qi})  ──  GloVe gain = +{delta:.2f}")
    print(f"│  Query Subject : {query_text}")
    print(f"│  True Type     : {query_type}")
    print(f"│")
    print(f"│  TF-IDF Results (P@3 = {tfidf_p5:.2f}) ← keyword matching")
    for rank, (_, subj, typ) in enumerate(ti3, 1):
        match = "✓" if typ == query_type else "✗"
        print(f"│    {rank}. [{match}] {subj[:60]}  [{typ}]")
    print(f"│")
    print(f"│  GloVe Results  (P@3 = {glove_p5:.2f}) ← semantic matching")
    for rank, (_, subj, typ) in enumerate(gi3, 1):
        match = "✓" if typ == query_type else "✗"
        print(f"│    {rank}. [{match}] {subj[:60]}  [{typ}]")
    print(f"│")
    print(f"│  WHY GloVe wins: It understands synonyms and context (e.g.")
    print(f"│  'broken' ≈ 'damaged', 'charge' ≈ 'billing') while TF-IDF")
    print(f"│  only matches exact keywords.")
    print(f"└{'─'*65}")

# ==============================================================
# GRADIO UI APP
# ==============================================================

# ── CELL 26 : Ticket-type predictor (k-NN with hybrid score) ──
def predict_ticket_type(query, top_k=5):
    res   = hybrid_search(query, tfidf_dense_gpu, glove_matrix,
                          word2idx, idf_vector, embedding_layer,
                          alpha=0.4, top_k=top_k)
    idxs  = [i for _, i, _ in res["hybrid"]]
    types = df["Ticket Type"].iloc[idxs].tolist()
    return Counter(types).most_common(1)[0][0]

# ── CELL 27 : Gradio search callback ──────────────────────────
def gradio_search(query: str, alpha: float):
    if not query.strip():
        return "Please enter a query.", pd.DataFrame()
    pred = predict_ticket_type(query)
    res  = hybrid_search(query, tfidf_dense_gpu, glove_matrix,
                         word2idx, idf_vector, embedding_layer,
                         alpha=alpha, top_k=3)
    rows = []
    for rank, idx, score in res["hybrid"]:
        rows.append({
            "Rank"           : rank,
            "Subject"        : df["Ticket Subject"].iloc[idx],
            "Ticket Type"    : df["Ticket Type"].iloc[idx],
            "Ticket Priority": df["Ticket Priority"].iloc[idx],
            "Hybrid Score"   : round(score, 4),
        })
    return pred, pd.DataFrame(rows).set_index("Rank")

# ── CELL 28 : Build & launch Gradio interface ──────────────────
import gradio as gr

with gr.Blocks(title="HSRIS – Hybrid Semantic Retrieval") as demo:
    gr.Markdown(
        "# 🔍 Hybrid Semantic Retrieval & Intelligence System\n"
        "Combines **TF-IDF** sparse retrieval with **GloVe** dense embeddings.\n"
        "Adjust α to shift weight between keyword-matching and semantic-matching."
    )
    with gr.Row():
        query_box    = gr.Textbox(label="Your Query",
                                  placeholder="e.g. my payment failed, need refund",
                                  lines=3, scale=3)
        alpha_slider = gr.Slider(0.0, 1.0, value=0.4, step=0.05,
                                 label="α  (TF-IDF weight;  1-α = GloVe weight)",
                                 scale=1)
    search_btn   = gr.Button("🔎 Search", variant="primary")
    pred_box     = gr.Textbox(label="🏷️ Predicted Ticket Type", interactive=False)
    result_table = gr.Dataframe(label="📋 Top 3 Similar Tickets", wrap=True)

    search_btn.click(fn=gradio_search,
                     inputs=[query_box, alpha_slider],
                     outputs=[pred_box, result_table])

    gr.Examples(
        examples=[
            ["internet keeps dropping every hour",        0.4],
            ["double charged on my credit card",          0.3],
            ["cannot log in after password reset",        0.5],
            ["damaged product I want a replacement",      0.4],
            ["software crashes when opening settings",    0.6],
        ],
        inputs=[query_box, alpha_slider],
    )

# share=True gives a public URL valid 72 h — useful on Kaggle
demo.launch(share=True)
