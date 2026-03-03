# Evaluation

Similarity Matrices for visualizing and quantitative Analyses

## Imports & Setup


```python
from sentence_transformers import SentenceTransformer
import numpy as np
import chromadb
import matplotlib.pyplot as plt
import warnings

from config import Config

warnings.filterwarnings("ignore") # suppress model loading warnings

client = chromadb.PersistentClient(Config.DB_PATH) # connect to the persistent ChromaDB on disk
```

    C:\Users\Battlestation\PycharmProjects\00_python-ki-advanced\pplx_soloprojekt\.venv\Lib\site-packages\tqdm\auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm
    

## Test Queries


```python
test_queries = Config.TEST_QUERIES
ground_truth = Config.GROUND_TRUTH

print("Test queries with ground truth:")
for idx, (query, species) in enumerate(ground_truth.items()):
    print(f"  {idx+1}. Query:  {query}")
    print(f"      Answer: {species}")
```

    Test queries with ground truth:
      1. Query:  bird that hunts fish near rivers
          Answer: Common kingfisher
      2. Query:  nocturnal hunter of small mammals
          Answer: Western barn owl
      3. Query:  bird that never lands on the ground
          Answer: Common swift
      4. Query:  bird that lays eggs in other birds nests
          Answer: Common cuckoo
      5. Query:  small bird with a red chest
          Answer: European robin
      6. Query:  large white bird that migrates to Africa
          Answer: White stork
      7. Query:  bird known for its singing in gardens
          Answer: Common blackbird
    


```python
def cosine_sim_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Berechnet die Cosine Similarity Matrix für eine Menge von Embeddings.

    TECHNISCHE ERKLÄRUNG:
    Normalisiert zuerst alle Vektoren auf Länge 1,
    dann ist die Cosine Similarity = Dot Product der normierten Vektoren.
    Matrix-Multiplikation macht das für alle Paare auf einmal.
    """
    # Normalisieren
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / norms
    # Similarity Matrix durch Matrix-Multiplikation
    return normalized @ normalized.T
```


```python
def plot_similarity_matrix(matrix: np.ndarray, labels: list, title: str, ax):
    """Zeichnet eine Similarity Matrix als Heatmap."""
    im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title(title)
    plt.colorbar(im, ax=ax)

    # Werte in Zellen eintragen
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{matrix[i,j]:.2f}",
                   ha="center", va="center",
                   color="black" if matrix[i,j] < 0.7 else "white",
                   fontsize=7)
```

## Model comparison Matrices

- Each cell (i, j) is the cosine similarity between query i and query j as vectors in each model's embedding space.
- Everything cell (except for the diagonal) shows how semantically similar the queries themselves are to each other, according to each model.


```python
def get_lower_triangle(matrix: np.ndarray) -> np.ndarray:
    """Returns a copy of the matrix with the upper triangle set to NaN for cleaner plotting.
    The diagonal (score = 1.0) is kept since it labels each query against itself."""
    masked = matrix.astype(float).copy()
    upper_idx = np.triu_indices_from(masked, k=1)
    masked[upper_idx] = np.nan
    return masked

labels = [q[:20] + "..." if len(q) > 20 else q for q in test_queries]

# load models
mini = SentenceTransformer("all-MiniLM-L6-v2")
pplx = SentenceTransformer("perplexity-ai/pplx-embed-v1-0.6B", trust_remote_code=True)

# Create embeddings
mini_query_embeddings = mini.encode(test_queries)
pplx_query_embeddings = pplx.encode(test_queries)

# Similarity Matrices
mini_sim = cosine_sim_matrix(mini_query_embeddings.astype(np.float32))
pplx_sim = cosine_sim_matrix(pplx_query_embeddings.astype(np.float32))

# mask upper half for display only
mini_sim_plot = get_lower_triangle(mini_sim)
pplx_sim_plot = get_lower_triangle(pplx_sim)

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
plot_similarity_matrix(mini_sim_plot, labels, "MiniLM (384 dim)\nSimilarity Matrix", ax1)
plot_similarity_matrix(pplx_sim_plot, labels, "pplx-embed (1024 dim)\nSimilarity Matrix", ax2)
plt.suptitle("Embedding Model Comparison — Similarity Matrix", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("results/confusion_heatmap.png", dpi=150, bbox_inches='tight')
print("Saved: results/confusion_heatmap.png")
plt.show()
```

    Loading weights: 100%|██████████| 103/103 [00:00<00:00, 1912.16it/s, Materializing param=pooler.dense.weight]                             
    [1mBertModel LOAD REPORT[0m from: sentence-transformers/all-MiniLM-L6-v2
    Key                     | Status     |  | 
    ------------------------+------------+--+-
    embeddings.position_ids | UNEXPECTED |  | 
    
    [3mNotes:
    - UNEXPECTED[3m	:can be ignored when loading from different task/architecture; not ok if you expect identical arch.[0m
    Loading weights: 100%|██████████| 310/310 [00:00<00:00, 1445.19it/s, Materializing param=norm.weight]                              
    

    Saved: results/confusion_heatmap.png
    


    
![png](03_evaluation_files/03_evaluation_8_2.png)
    


## Insights

- MiniLM shows higher similarity scores across most query pairs. This is because 384 dimensions give the model less room to separate distinct concepts — unrelated queries end up closer together in the embedding space than they should be

- pplx-embed shows generally lower off-diagonal scores (around 0.3), meaning it places these queries further apart from each other. This indicates stronger semantic separation — the model distinguishes between different meanings more precisely, which is why it performs better at retrieval.

## QUANTITATIVE ANALYSE


```python
# Average Similarity between all pairs (off-diagonal)
n = len(test_queries)
mask = ~np.eye(n, dtype=bool)

mini_avg = mini_sim[mask].mean()
pplx_avg = pplx_sim[mask].mean()

print(f"\nAverage Cosine Similarity (all pairs):")
print(f"  MiniLM:       {mini_avg:.4f}")
print(f"  pplx-embed:   {pplx_avg:.4f}")
print(f"\nWhat does this mean? Higher = model sees everything as more similar (less separation)")
print(f"                     Lower  = model separates different texts more precisely")

# Where is the largest difference?
diff_matrix = np.abs(pplx_sim - mini_sim)
max_diff_idx = np.unravel_index(np.argmax(diff_matrix * mask), diff_matrix.shape)
i, j = max_diff_idx
print(f"\nLargest difference between the models:")
print(f"  Query 1: '{test_queries[i]}'")
print(f"  Query 2: '{test_queries[j]}'")
print(f"  MiniLM similarity:        {mini_sim[i,j]:.4f}")
print(f"  pplx-embed similarity:    {pplx_sim[i,j]:.4f}")
print(f"  Difference:               {diff_matrix[i,j]:.4f}")
```

    
    Average Cosine Similarity (all pairs):
      MiniLM:       0.4159
      pplx-embed:   0.2482
    
    What does this mean? Higher = model sees everything as more similar (less separation)
                         Lower  = model separates different texts more precisely
    
    Largest difference between the models:
      Query 1: 'bird that never lands on the ground'
      Query 2: 'bird that lays eggs in other birds nests'
      MiniLM similarity:        0.5734
      pplx-embed similarity:    0.2393
      Difference:               0.3341
    
