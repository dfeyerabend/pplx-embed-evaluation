"""
04_gradio_app.py
Live Demo: Semantische Suche mit beiden Modellen

AUFGABE:
- Gradio Interface das beide Modelle live vergleicht
- Eingabe: Query
- Ausgabe: Top-3 Ergebnisse für beide Modelle nebeneinander
"""

import gradio as gr
from sentence_transformers import SentenceTransformer
import numpy as np
from numpy.linalg import norm
import chromadb
import warnings
warnings.filterwarnings("ignore")

from config import Config

# ─────────────────────────────────────────────────────────────
# Models are loaded once at startup, not on every query
# loading a model takes several seconds, so doing it inside the function
# would make every search slow.
# ─────────────────────────────────────────────────────────────
print("Loading models...")
mini = SentenceTransformer("all-MiniLM-L6-v2")
pplx = SentenceTransformer("perplexity-ai/pplx-embed-v1-0.6B", trust_remote_code=True)
print("Ready!\n")

# Connect to the existing database — no need to re-encode anything
client          = chromadb.PersistentClient(Config.DB_PATH)
collection_mini = client.get_collection(name="birds_minilm")
collection_pplx = client.get_collection(name="birds_pplx")

def search(query: str, top_k: int = 3) -> tuple[str, str]:
    """
    Runs the query against both ChromaDB collections and returns
    the top-k results for each model as formatted strings.
    """
    if not query.strip():
        return "Please enter a query.", "Please enter a query."

    def get_results(model, collection):
        q_emb  = model.encode(query)                                     # encode the query into a vector
        all_entries = collection.get(include=["embeddings", "documents"])# load all chunks

        scores = [
            (float(np.dot(q_emb, all_entries["embeddings"][i]) /
                   (norm(q_emb) * norm(all_entries["embeddings"][i]))),
             all_entries["documents"][i],
             all_entries["ids"][i])
            for i in range(len(all_entries["ids"]))
        ]
        scores.sort(key=lambda x: x[0], reverse=True)

        output = ""
        for rank, (score, text, chunk_id) in enumerate(scores[:top_k]):
            species = " ".join(chunk_id.split("_")[:-1])                 # "White_stork_26" → "White stork"
            output += f"#{rank+1}  {score:.4f}  [{species}]\n{text[:200]}...\n\n"
        return output

    mini_results = get_results(mini, collection_mini)
    pplx_results = get_results(pplx, collection_pplx)
    return mini_results, pplx_results


with gr.Blocks(title="pplx-embed vs MiniLM") as demo:
    gr.Markdown("# Embedding Model Comparison\npplx-embed-v1-0.6B vs all-MiniLM-L6-v2")

    with gr.Row():
        query_input  = gr.Textbox(label="Your query", placeholder="Describe a bird...", lines=2)
        top_k_slider = gr.Slider(1, 5, value=3, step=1, label="Top-K results")

    search_btn = gr.Button("Search", variant="primary")

    with gr.Row():
        mini_output = gr.Textbox(label="MiniLM (384 dim)", lines=10)
        pplx_output = gr.Textbox(label="pplx-embed (1024 dim)", lines=10)

    search_btn.click(
        fn=search,
        inputs=[query_input, top_k_slider],
        outputs=[mini_output, pplx_output]
    )

    gr.Examples(
        examples=[[q] for q in Config.TEST_QUERIES],                     # one example row per test query
        inputs=query_input
    )

demo.launch(share=False)