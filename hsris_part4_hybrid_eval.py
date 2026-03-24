
# ============================================================
# HSRIS - Part 4: Hybrid Search, Dual-GPU, Evaluation & Viz
# ============================================================

import torch
import torch.nn as nn
import numpy as np
import pandas as pd

# ── CELL 17: Hybrid Search Function ──────────────────────────
# Final Score = α × TF-IDF_similarity + (1-α) × GloVe_similarity

def hybrid_search(
    query: str,
    tfidf_corpus: torch.Tensor,       # (N, V) dense, on device
    glove_corpus:  torch.Tensor,       # (N, D) on device
    vocab_tfidf:   dict,
    idf_vec:       np.ndarray,
    vocab_glove:   dict,
    emb_layer:     nn.Embedding,
    alpha: float = 0.4,
    top_k: int   = 5,
):
    """
    Hybrid retrieval combining sparse TF-IDF and dense GloVe.

    Parameters
    ----------
    alpha : float – weight for TF-IDF (1-alpha → GloVe)
    top_k : int   – number of results to return

    Returns
    -------
    dict with keys: hybrid, tfidf_only, glove_only (each: list of (rank, df_idx, score))
    """
    # ── 1. Vectorise query with TF-IDF ───────────────────────
    q_tfidf = vectorise_query_tfidf(query, vocab_tfidf, idf_vec)  # (V,)

    # ── 2. TF-IDF cosine similarity ──────────────────────────
    tfidf_sims = cosine_similarity_matrix(q_tfidf, tfidf_corpus)  # (N,)

    # ── 3. Vectorise query with GloVe ────────────────────────
    q_glove = query_glove_embedding(query, vocab_glove, idf_vec, emb_layer)  # (D,)

    # ── 4. GloVe cosine similarity ───────────────────────────
    glove_sims = cosine_similarity_matrix(q_glove, glove_corpus)  # (N,)

    # ── 5. Combine ───────────────────────────────────────────
    hybrid_sims = alpha * tfidf_sims + (1 - alpha) * glove_sims   # (N,)

    def top_results(sims, k):
        topk  = torch.topk(sims, k)
        idxs  = topk.indices.cpu().numpy()
        scores = topk.values.cpu().numpy()
        return [(r+1, int(i), float(s)) for r, (i, s) in enumerate(zip(idxs, scores))]

    return {
        "hybrid"     : top_results(hybrid_sims, top_k),
        "tfidf_only" : top_results(tfidf_sims,  top_k),
        "glove_only" : top_results(glove_sims,  top_k),
    }

# ── CELL 18: Task 1 – Full Pipeline over all rows ────────────
# Verify that all three representations are correctly built
# and share the same row index.

print("=== PIPELINE SANITY CHECK ===")
print(f"Dataset rows            : {len(df)}")
print(f"TF-IDF dense GPU shape  : {tfidf_dense_gpu.shape}")
print(f"GloVe matrix GPU shape  : {glove_matrix.shape}")
print(f"One-Hot OHE GPU shape   : {channel_ohe_gpu.shape}")
print(f"Priority labels shape   : {priority_labels.shape}")
# All first dims must equal len(df)
assert tfidf_dense_gpu.shape[0] == len(df)
assert glove_matrix.shape[0]    == len(df)
assert channel_ohe_gpu.shape[0] == len(df)
print("✓ All representations aligned on row index.")

# ── CELL 19: Task 2 – Hybrid Search Demo ─────────────────────
QUERY = "my payment is failing and I need a refund urgently"
print(f"\nQuery: '{QUERY}'\n")

results = hybrid_search(
    query        = QUERY,
    tfidf_corpus = tfidf_dense_gpu,
    glove_corpus = glove_matrix,
    vocab_tfidf  = word2idx,
    idf_vec      = idf_vector,
    vocab_glove  = word2idx,
    emb_layer    = embedding_layer,
    alpha        = 0.4,
    top_k        = 5,
)

print("─── HYBRID RESULTS (α=0.4) ───")
for rank, idx, score in results["hybrid"]:
    print(f"  {rank}. [{idx}] score={score:.4f}  |  {df['Ticket Subject'].iloc[idx]}")

print("\n─── TF-IDF ONLY ───")
for rank, idx, score in results["tfidf_only"]:
    print(f"  {rank}. [{idx}] score={score:.4f}  |  {df['Ticket Subject'].iloc[idx]}")

print("\n─── GloVe ONLY ───")
for rank, idx, score in results["glove_only"]:
    print(f"  {rank}. [{idx}] score={score:.4f}  |  {df['Ticket Subject'].iloc[idx]}")

# ── CELL 20: Task 3 – Dual GPU Batch Processing ──────────────
# Wrap the embedding model in DataParallel if 2+ GPUs available.

class EmbeddingModel(nn.Module):
    """Thin wrapper so DataParallel can split batch across GPUs."""
    def __init__(self, emb_layer):
        super().__init__()
        self.emb = emb_layer

    def forward(self, indices):          # indices: (B, seq_len)
        return self.emb(indices)         # (B, seq_len, D)

if torch.cuda.device_count() >= 2:
    emb_model = nn.DataParallel(EmbeddingModel(embedding_layer))
    print(f"DataParallel on {torch.cuda.device_count()} GPUs.")
else:
    emb_model = EmbeddingModel(embedding_layer)
    print("Single GPU / CPU mode.")

emb_model = emb_model.to(device)

# ── Batch query simulation ───────────────────────────────────
BATCH_SIZE = 100

def process_batch_queries(query_list, batch_size=100):
    """
    Process a batch of raw queries and return hybrid scores.
    Useful for evaluating many queries efficiently.
    """
    all_results = []
    for i in range(0, len(query_list), batch_size):
        batch = query_list[i : i + batch_size]
        for q in batch:
            r = hybrid_search(
                q, tfidf_dense_gpu, glove_matrix,
                word2idx, idf_vector, word2idx,
                embedding_layer, alpha=0.4, top_k=5,
            )
            all_results.append(r)
        print(f"  Processed {min(i+batch_size, len(query_list))}/{len(query_list)}")
    return all_results

# Create 100 dummy queries from random ticket subjects
sample_queries = df["Ticket Subject"].sample(100, random_state=42).tolist()
print("\nProcessing batch of 100 queries …")
batch_results  = process_batch_queries(sample_queries, batch_size=100)
print(f"Batch done. Results count: {len(batch_results)}")

# ── CELL 21: Visualization – Side-by-Side TF-IDF vs GloVe ───
# We use pandas DataFrames to build a clear comparison table.

def compare_results_table(query, results_dict, df_source):
    """Return a DataFrame comparing TF-IDF vs GloVe top-5."""
    rows = []
    for rank in range(5):
        _, ti, ts = results_dict["tfidf_only"][rank]
        _, gi, gs = results_dict["glove_only"][rank]
        rows.append({
            "Rank"          : rank + 1,
            "TF-IDF Subject": df_source["Ticket Subject"].iloc[ti],
            "TF-IDF Score"  : round(ts, 4),
            "GloVe Subject" : df_source["Ticket Subject"].iloc[gi],
            "GloVe Score"   : round(gs, 4),
        })
    tbl = pd.DataFrame(rows).set_index("Rank")
    print(f"\n{'='*70}")
    print(f"Query: {query}")
    print(f"{'='*70}")
    print(tbl.to_string())
    return tbl

cmp_table = compare_results_table(QUERY, results, df)

# ── CELL 22: Evaluation – Precision@5 ───────────────────────
# We use Ticket Type as the "relevance" label.
# A result is relevant if its Ticket Type matches the query doc's type.

def precision_at_k(query_idx, result_indices, label_series, k=5):
    """
    Treat tickets with the same Ticket Type as relevant.
    precision@k = (# relevant in top-k) / k
    """
    true_label = label_series.iloc[query_idx]
    hits = sum(
        1 for idx in result_indices[:k]
        if label_series.iloc[idx] == true_label
    )
    return hits / k

# Evaluate 50 random tickets
eval_indices = list(range(0, 500, 10))   # every 10th ticket → 50 examples
p5_tfidf, p5_glove, p5_hybrid = [], [], []

print("\nRunning Precision@5 evaluation …")
for qi in eval_indices:
    q_text = df["combined_text"].iloc[qi]
    res    = hybrid_search(
        q_text, tfidf_dense_gpu, glove_matrix,
        word2idx, idf_vector, word2idx,
        embedding_layer, alpha=0.4, top_k=6,
    )
    # Exclude the query document itself (it always matches perfectly)
    def filter_self(res_list, qi):
        return [idx for _, idx, _ in res_list if idx != qi][:5]

    ti_idx  = filter_self(res["tfidf_only"],  qi)
    gi_idx  = filter_self(res["glove_only"],   qi)
    hi_idx  = filter_self(res["hybrid"],       qi)

    p5_tfidf.append(precision_at_k(qi, ti_idx,  df["Ticket Type"]))
    p5_glove.append( precision_at_k(qi, gi_idx,  df["Ticket Type"]))
    p5_hybrid.append(precision_at_k(qi, hi_idx,  df["Ticket Type"]))

print(f"\nPrecision@5 Results (over {len(eval_indices)} queries):")
print(f"  TF-IDF : {np.mean(p5_tfidf):.4f}")
print(f"  GloVe  : {np.mean(p5_glove):.4f}")
print(f"  Hybrid : {np.mean(p5_hybrid):.4f}")

# ── CELL 23: 5 cases where GloVe > TF-IDF ───────────────────
print("\n=== 5 Examples Where GloVe Outperforms TF-IDF ===")
glove_wins = [(i, p5_glove[j] - p5_tfidf[j])
              for j, i in enumerate(eval_indices)
              if p5_glove[j] > p5_tfidf[j]]
glove_wins.sort(key=lambda x: -x[1])

for case_num, (qi, delta) in enumerate(glove_wins[:5], 1):
    q_text = df["Ticket Subject"].iloc[qi]
    print(f"\nCase {case_num}: Row {qi}  |  GloVe gain = +{delta:.2f}")
    print(f"  Query: {q_text}")
    res = hybrid_search(
        df["combined_text"].iloc[qi],
        tfidf_dense_gpu, glove_matrix,
        word2idx, idf_vector, word2idx,
        embedding_layer, alpha=0.4, top_k=6
    )
    ti_idx = [idx for _, idx, _ in res["tfidf_only"] if idx != qi][:3]
    gi_idx = [idx for _, idx, _ in res["glove_only"]  if idx != qi][:3]
    print(f"  TF-IDF top-3: {[df['Ticket Subject'].iloc[i] for i in ti_idx]}")
    print(f"  GloVe  top-3: {[df['Ticket Subject'].iloc[i] for i in gi_idx]}")
