# 🐦 Bird Search — Embedding Model Comparison

> **Learning Project**: Evaluating Perplexity AI's new `pplx-embed-v1-0.6B` embedding model against the `all-MiniLM-L6-v2` baseline on a real semantic search dataset — 10 bird species from English Wikipedia.

---

## 🎯 What This Is

A complete embedding model evaluation pipeline built as the Week 4 Solo Bonus Project for the KI & Python module at Morphos GmbH.

The central question: **Is pplx-embed worth switching to in a real RAG system?**

Both models are tested on identical data — 271 overlapping text chunks from Wikipedia — using semantic queries that require actual understanding, not keyword matching.

---

## 🏆 Project Structure

```
pplx_soloprojekt/
├── data/
│   └── build_database.py          ← Fetches Wikipedia, chunks text, builds ChromaDB
├── scripts/
│   └── test_database.py           ← Verifies database contents
├── bird_database/                 ← ChromaDB persistent storage (generated, not in repo)
├── results/                       ← Output folder for saved plots
├── 01_embedding_comparison.ipynb  ← Manual cosine similarity comparison
├── 02_chromadb_comparison.ipynb   ← Same comparison via ChromaDB query API
├── 03_evaluation.ipynb            ← Similarity matrix + quantitative analysis
├── 04_gradio_app.py               ← Live interactive demo
├── config.py                      ← Central config — queries, paths, ground truth
└── utils.py                       ← Shared helpers (truncate, evaluate)
```

---

## 🔬 The Two Models

| Model | Parameters | Dimensions | Released |
|---|---|---|---|
| `all-MiniLM-L6-v2` | 22M | 384 | 2021 |
| `perplexity-ai/pplx-embed-v1-0.6B` | 600M | 1024 | Feb 2025 |

pplx-embed scores ~69% on the MTEB multilingual retrieval benchmark vs ~45% for MiniLM — roughly 54% better retrieval quality with 27x more parameters.

---

## 📓 The Notebooks

### `01_embedding_comparison.ipynb` — Manual Search
Loads both models, encodes queries manually, computes cosine similarity against all stored chunks, and evaluates results against ground truth.

**Result: MiniLM 6/7 — pplx-embed 7/7**

The only failure: MiniLM could not identify the Common swift for the query *"bird that never lands on the ground"* — it returned Common blackbird instead. pplx-embed's larger embedding space correctly separated this semantically unusual description.

### `02_chromadb_comparison.ipynb` — ChromaDB Query API
The same evaluation run through ChromaDB's built-in query pipeline — the setup a real RAG system would use. Demonstrates that switching models requires exactly **one line of code change**.

### `03_evaluation.ipynb` — Similarity Matrix
Computes cosine similarity between all query pairs for both models and visualises the result as a heatmap. Shows that pplx-embed achieves stronger semantic separation (avg off-diagonal similarity: **0.25** vs MiniLM's **0.42**).

The largest single difference between the models was between *"bird that never lands on the ground"* and *"bird that lays eggs in other birds nests"* — MiniLM scored them at 0.57 similarity (nearly the same concept to the model), pplx-embed correctly separated them at 0.24.

### `04_gradio_app.py` — Live Demo
Interactive web UI to test any query against both models side by side in real time.

```bash
python 04_gradio_app.py
```

Local: `http://localhost:7860`

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+

### Installation

```bash
git clone https://github.com/yourusername/pplx_soloprojekt.git
cd pplx_soloprojekt

python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

### Build the Database

Run once to fetch Wikipedia articles and populate ChromaDB:

```bash
python data/build_database.py
```

This downloads 10 Wikipedia articles, splits them into 150-word overlapping chunks, and saves them into two ChromaDB collections — one per model. The pplx model (~1.2GB) will be downloaded from HuggingFace on first run.

### Verify the Database

```bash
python scripts/test_database.py
```

### Run the Gradio Demo

```bash
python 04_gradio_app.py
```

---

## 📦 Dependencies

```
chromadb               # Vector database
gradio                 # Web UI
sentence-transformers  # Embedding models
wikipedia              # Wikipedia article fetching
numpy                  # Numerical operations
matplotlib             # Similarity matrix visualisation
```

---

## 🔑 Key Findings

- pplx-embed outperformed MiniLM on the hardest semantic queries — cases where the description shares no keywords with the answer
- The embedding space separation is meaningfully better: pplx-embed's average inter-query similarity is 40% lower than MiniLM's
- Switching models in a ChromaDB RAG system requires changing one argument — the rest of the pipeline is unchanged
- The main tradeoff is infrastructure cost: pplx-embed is ~1.2GB vs MiniLM's ~90MB

---

## ✏️ Author

**Dennis Feyerabend**
KI & Python Modul — Morphos GmbH — February/March 2026

---

## 📝 License

Created as part of an AI & Python training program at Morphos GmbH. Learning project for educational purposes.
