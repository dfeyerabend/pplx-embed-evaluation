"""
build_database.py

What this script does:
1. Fetches Wikipedia articles for 10 bird species
2. Cleans and splits each article into overlapping text chunks
3. Saves all chunks into a persistent ChromaDB database
4. Creates two collections — one per embedding model — for fair comparison

Run this script ONCE to build the database.
After that, use search.py to query it.
"""

import wikipedia                           # fetches Wikipedia article text
import re                                  # for cleaning text
import chromadb                            # vector database
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Config


# ─────────────────────────────────────────────────────────────
# CONFIGURATION FOR DATABASE
# ─────────────────────────────────────────────────────────────

CHUNK_SIZE = 150        # how many words per chunk
CHUNK_OVERLAP = 20      # chunk overlap size (N words)
DATABASE_PATH = Config.DB_PATH

BIRD_SPECIES = [
    "Common blackbird",
    "European robin",
    "Great tit",
    "White stork",
    "Common kingfisher",
    "Western barn owl",
    "Eurasian jay",
    "Common swift",
    "European goldfinch",
    "Common cuckoo",
]


# ─────────────────────────────────────────────────────────────
# STEP 1: Clean raw Wikipedia text
# Wikipedia articles contain reference numbers like [1] and extra spaces.
# This function removes them so chunks contain only clean readable text.
# ─────────────────────────────────────────────────────────────

def clean_text(raw_text: str) -> str:
    """
    Removes Wikipedia reference numbers and normalises whitespace.
    """
    text = re.sub(r'\[\d+\]', '', raw_text)   # remove [1], [42] style references
    text = re.sub(r'\s+', ' ', text)           # collapse multiple spaces into one
    return text.strip()                         # remove leading/trailing whitespace


# ─────────────────────────────────────────────────────────────
# STEP 2: Split a long text into overlapping chunks
#
# OVERLAP EXPLAINED:
# Without overlap, a sentence at a chunk boundary gets cut in half.
# With overlap, both neighbouring chunks share those boundary words,
# so no idea is lost between chunks.
#
# LAST CHUNK NOTE:
# The last chunk will likely be shorter than CHUNK_SIZE words.
# We intentionally do NOT pad it — adding empty words would
# distort the embedding. Shorter last chunks are standard practice.
# ─────────────────────────────────────────────────────────────

def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Splits text into chunks of `chunk_size` words.
    Each chunk shares `overlap` words with the next chunk.
    The last chunk may be shorter — this is intentional and correct.
    """
    words = text.split()          # split the full text into a list of words
    chunks = []                   # list to collect chunks in
    start = 0                     # word index where the current chunk begins

    while start < len(words):
        end = start + chunk_size                  # word index where this chunk ends
        chunk_words = words[start:end]            # slice out the words for this chunk
        chunk_text = " ".join(chunk_words)        # rejoin them into a readable string
        chunks.append(chunk_text)                 # save this chunk

        # Move forward by (chunk_size - overlap) words.
        # This means the NEXT chunk starts a bit earlier than where this one ended,
        # creating the shared overlap region.
        start += chunk_size - overlap

    return chunks


# ─────────────────────────────────────────────────────────────
# STEP 3: Fetch one Wikipedia article and return its chunks
# ─────────────────────────────────────────────────────────────

def fetch_and_chunk(species_name: str) -> list[dict]:
    """
    Fetches the Wikipedia article for one species.
    Returns a list of chunk dicts ready to insert into ChromaDB.
    Returns an empty list if the article cannot be found.
    """
    print(f"  Loading: {species_name}...")

    try:
        # auto_suggest=False prevents Wikipedia from silently redirecting
        # e.g. "Common blackbird" → some disambiguation page
        page = wikipedia.page(species_name, auto_suggest=False)

    except wikipedia.DisambiguationError as e:
        # Happens when the name matches multiple articles (e.g. "Robin")
        print(f"    Ambiguous name, trying first suggestion: {e.options[0]}")
        page = wikipedia.page(e.options[0], auto_suggest=False)

    except wikipedia.PageError:
        print(f"    Article not found for '{species_name}', skipping.")
        return []   # return empty list so the loop can continue

    clean = clean_text(page.content)                         # clean the raw article text
    chunks = split_into_chunks(clean, CHUNK_SIZE, CHUNK_OVERLAP)   # split into chunks

    # Build one dict per chunk — this is the format ChromaDB expects
    chunk_dicts = []
    for i, chunk_text in enumerate(chunks):
        chunk_dicts.append({
            "text":        chunk_text,        # the actual content we embed and search
            "source_url":  page.url,          # link back to the full Wikipedia article
            "species":     species_name,      # which bird this chunk came from
            "source":      "wikipedia",       # useful if we add other sources later
            "chunk_index": i,                 # position of this chunk within the article
        })

    print(f"    Created {len(chunks)} chunks (last chunk: {len(chunks[-1].split())} words)")
    return chunk_dicts


# ─────────────────────────────────────────────────────────────
# STEP 4: Build both ChromaDB collections
#
# WHY TWO COLLECTIONS?
# ChromaDB only allows one embedding function per collection.
# We need separate collections for MiniLM and pplx-embed
# because their embeddings have different dimensions (384 vs 1024).
# Both collections contain identical text — only the vectors differ.
# ─────────────────────────────────────────────────────────────

def build_database():
    """
    Fetches all Wikipedia articles, creates chunks,
    and saves them into two ChromaDB collections on disk.
    """

    # ── Embedding functions ──
    mini_ef = SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    pplx_ef = SentenceTransformerEmbeddingFunction(
        model_name="perplexity-ai/pplx-embed-v1-0.6B",
        trust_remote_code=True        # required because pplx uses custom model code
    )

    # ── Connect to persistent database on disk ──
    # If the folder doesn't exist yet, ChromaDB creates it automatically.
    client = chromadb.PersistentClient(path=DATABASE_PATH)

    # ── Create (or reopen) the two collections ──
    collection_mini = client.get_or_create_collection(
        name="birds_minilm",
        embedding_function=mini_ef
    )
    collection_pplx = client.get_or_create_collection(
        name="birds_pplx",
        embedding_function=pplx_ef
    )

    # ── Fetch and insert all species ──
    wikipedia.set_lang("en")     # make sure we're using English Wikipedia
    total_chunks = 0

    for species_name in BIRD_SPECIES:
        chunk_dicts = fetch_and_chunk(species_name)

        if not chunk_dicts:
            continue    # skip if article was not found

        # Prepare data in the format ChromaDB expects
        texts = [entry["text"] for entry in chunk_dicts]      # list of strings

        # Each chunk needs a unique ID in ChromaDB.
        # We combine species name and chunk index to guarantee uniqueness.
        ids = [
            f"{species_name.replace(' ', '_')}_{entry['chunk_index']}"
            for entry in chunk_dicts
        ]

        # Metadata is everything except the text itself
        metadatas = [
            {
                "source_url":  entry["source_url"],
                "species":     entry["species"],
                "source":      entry["source"],
                "chunk_index": entry["chunk_index"],
            }
            for entry in chunk_dicts
        ]

        # Insert into BOTH collections — same text, different embeddings
        collection_mini.add(documents=texts, ids=ids, metadatas=metadatas)
        collection_pplx.add(documents=texts, ids=ids, metadatas=metadatas)

        total_chunks += len(chunk_dicts)

    print(f"\n{'='*50}")
    print(f"Database complete!")
    print(f"  Species loaded: {len(BIRD_SPECIES)}")
    print(f"  Total chunks:   {total_chunks}")
    print(f"  Saved to:       {DATABASE_PATH}")

# ─────────────────────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Building bird database...\n")
    build_database()