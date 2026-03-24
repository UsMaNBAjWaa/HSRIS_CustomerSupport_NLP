"""
build_notebook.py
Run this locally (Python 3.x) to assemble the 5 part files into
a single Kaggle Notebook: HSRIS_Kaggle_Notebook.ipynb
"""

import json, re, textwrap
from pathlib import Path

# ── helpers ──────────────────────────────────────────────────────────────────

def make_markdown_cell(text: str) -> dict:
    lines = [l + "\n" for l in text.strip().splitlines()]
    return {"cell_type": "markdown", "metadata": {}, "source": lines}

def make_code_cell(code: str) -> dict:
    lines = [l + "\n" for l in code.rstrip().splitlines()]
    return {
        "cell_type":       "code",
        "execution_count": None,
        "metadata":        {},
        "outputs":         [],
        "source":          lines,
    }

def py_to_cells(py_text: str):
    """
    Split a .py file into notebook cells.
    Rules:
      • Lines starting with  # ── CELL  begin a new CODE cell.
      • Lines starting with  # ===  become MARKDOWN cells (strip #).
    """
    cells  = []
    buffer = []
    in_md  = False

    def flush(buf, as_md=False):
        code = "\n".join(buf).strip()
        if not code:
            return
        if as_md:
            # strip leading # and spaces
            text = "\n".join(l.lstrip("# ") for l in buf).strip()
            cells.append(make_markdown_cell(text))
        else:
            cells.append(make_code_cell(code))

    for raw_line in py_text.splitlines():
        line = raw_line.rstrip()

        # ── separator → markdown ─────────────────────────────
        if re.match(r"^# ={20,}", line):
            flush(buffer, as_md=in_md)
            buffer = [line]
            in_md  = True
            continue

        # ── new code cell ─────────────────────────────────────
        if re.match(r"^# ── CELL \d+", line):
            flush(buffer, as_md=in_md)
            buffer = [line]
            in_md  = False
            continue

        buffer.append(raw_line)

    flush(buffer, as_md=in_md)
    return cells

# ── load the 5 part files ────────────────────────────────────────────────────
BASE = Path(__file__).parent

part_files = [
    "hsris_part1_encoders.py",
    "hsris_part2_sparse_retrieval.py",
    "hsris_part3_dense_layer.py",
    "hsris_part4_hybrid_eval.py",
    "hsris_part5_gradio_app.py",
]

all_cells = []

# Title cell
all_cells.append(make_markdown_cell(textwrap.dedent("""\
    # 🚀 Hybrid Semantic Retrieval & Intelligence System (HSRIS)
    **Platform:** Kaggle Notebook | **GPU:** Tesla T4 ×2  
    **Libraries:** PyTorch · NumPy · Pandas · Regex · Gradio  

    ### Pipeline Overview
    | Stage | Method | Output |
    |---|---|---|
    | Encoders | Label + One-Hot | Priority labels, Channel vectors |
    | Sparse Retrieval | TF-IDF (sparse tensors) | Keyword similarity |
    | Dense Retrieval | GloVe 300-d | Semantic similarity |
    | Hybrid Search | α·TF-IDF + (1-α)·GloVe | Final ranked results |
    | UI | Gradio | Interactive demo |
""")))

for fname in part_files:
    text = (BASE / fname).read_text(encoding="utf-8")
    all_cells.extend(py_to_cells(text))

# ── notebook skeleton ────────────────────────────────────────────────────────
notebook = {
    "nbformat":       4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language":     "python",
            "name":         "python3",
        },
        "language_info": {"name": "python", "version": "3.10.0"},
        "accelerator":   "GPU",
    },
    "cells": all_cells,
}

out_path = BASE / "HSRIS_Kaggle_Notebook.ipynb"
out_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"✅  Notebook written → {out_path}  ({len(all_cells)} cells)")
