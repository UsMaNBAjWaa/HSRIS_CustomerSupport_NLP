
# ============================================================
# HSRIS - Part 5: Gradio UI App
# ============================================================
# Run this cell at the end of the Kaggle Notebook.
# Gradio is allowed on Kaggle. Install with:
#   !pip install -q gradio
# ============================================================

# ── CELL 24: Install Gradio ───────────────────────────────────
# !pip install -q gradio

import gradio as gr
import torch

# ── CELL 25: Ticket Type classifier (nearest-neighbour) ──────
def predict_ticket_type(query: str, top_k: int = 1) -> str:
    """
    Simple k-NN Ticket Type prediction using hybrid similarity.
    Returns the most common Ticket Type among top-k matches.
    """
    res     = hybrid_search(
        query, tfidf_dense_gpu, glove_matrix,
        word2idx, idf_vector, word2idx,
        embedding_layer, alpha=0.4, top_k=top_k,
    )
    indices = [idx for _, idx, _ in res["hybrid"]]
    types   = df["Ticket Type"].iloc[indices].tolist()
    # Majority vote
    from collections import Counter
    return Counter(types).most_common(1)[0][0]

# ── CELL 26: Gradio search function ──────────────────────────
def gradio_search(query: str, alpha: float) -> tuple:
    """
    Called by Gradio on every button click.
    Returns:
        predicted_type : str
        results_table  : pandas DataFrame (for gr.Dataframe)
    """
    if not query.strip():
        return "Please enter a query.", pd.DataFrame()

    # Predict ticket type
    pred_type = predict_ticket_type(query, top_k=5)

    # Hybrid search
    results = hybrid_search(
        query, tfidf_dense_gpu, glove_matrix,
        word2idx, idf_vector, word2idx,
        embedding_layer, alpha=alpha, top_k=3,
    )

    rows = []
    for rank, idx, score in results["hybrid"]:
        rows.append({
            "Rank"           : rank,
            "Subject"        : df["Ticket Subject"].iloc[idx],
            "Ticket Type"    : df["Ticket Type"].iloc[idx],
            "Ticket Priority": df["Ticket Priority"].iloc[idx],
            "Hybrid Score"   : round(score, 4),
        })

    results_df = pd.DataFrame(rows).set_index("Rank")
    return pred_type, results_df

# ── CELL 27: Build Gradio Interface ──────────────────────────
with gr.Blocks(
    title="HSRIS – Hybrid Semantic Retrieval System",
    theme=gr.themes.Soft(),
) as demo:
    gr.Markdown(
        """
        # 🔍 Hybrid Semantic Retrieval & Intelligence System (HSRIS)
        **Combines TF-IDF sparse retrieval with GloVe dense embeddings.**

        Enter a customer support query below. The slider controls how much
        weight is given to TF-IDF vs. GloVe similarity.
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            query_box = gr.Textbox(
                label="🗒️ Your Query",
                placeholder="e.g. my payment failed and I need a refund",
                lines=3,
            )
        with gr.Column(scale=1):
            alpha_slider = gr.Slider(
                minimum=0.0, maximum=1.0, value=0.4, step=0.05,
                label="α – TF-IDF weight  (1-α = GloVe weight)",
            )

    search_btn = gr.Button("🔎 Search", variant="primary")

    with gr.Row():
        pred_label = gr.Textbox(
            label="🏷️ Predicted Ticket Type",
            interactive=False,
        )

    results_table = gr.Dataframe(
        label="📋 Top 3 Similar Tickets",
        wrap=True,
    )

    search_btn.click(
        fn=gradio_search,
        inputs=[query_box, alpha_slider],
        outputs=[pred_label, results_table],
    )

    gr.Examples(
        examples=[
            ["my internet connection keeps dropping every hour", 0.4],
            ["I was double charged on my credit card last month", 0.3],
            ["I cannot log into my account after password reset", 0.5],
            ["the product I received is damaged and I want a replacement", 0.4],
            ["software crashes when I open the settings page", 0.6],
        ],
        inputs=[query_box, alpha_slider],
    )

# ── CELL 28: Launch ───────────────────────────────────────────
# share=True creates a public URL valid for 72 hours on Kaggle
demo.launch(share=True)
