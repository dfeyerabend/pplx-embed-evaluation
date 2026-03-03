import chromadb
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Config

# We only need to check one collection — both have identical text
DATABASE_PATH = Config.DB_PATH
COLLECTION_TO_CHECK = Config.COLLECTION_NAMES[0]


def report_database():
    """
    Prints a species-by-species report of what is stored in the database.
    For each species: chunk count, Wikipedia URL, and one random chunk preview.
    """
    client = chromadb.PersistentClient(path=DATABASE_PATH)
    collection = client.get_collection(name=COLLECTION_TO_CHECK)

    print(f"Database: {DATABASE_PATH}")
    print(f"Collection: {COLLECTION_TO_CHECK}")
    print(f"Total chunks across all species: {collection.count()}")
    print("=" * 60)

    # ── Fetch ALL entries from the collection ──
    # All needed to group by species
    all_entries = collection.get(
        include=["documents", "metadatas"]   # we want text and metadata, not embeddings
    )

    # ── Group chunks by species ──
    # Build a dict: species_name → list of (document_text, metadata) tuples
    species_map = {}                                      # will hold grouped results

    for i in range(len(all_entries["ids"])):
        species = all_entries["metadatas"][i]["species"]  # get species name from metadata
        text    = all_entries["documents"][i]             # get chunk text
        meta    = all_entries["metadatas"][i]             # get full metadata dict

        if species not in species_map:
            species_map[species] = []                     # create empty list for new species

        species_map[species].append({                     # append this chunk's data
            "text": text,
            "meta": meta,
        })

    # ── Print report for each species ──
    for species_name, chunks in sorted(species_map.items()):   # sorted = alphabetical order

        # All chunks of a species share the same URL — just take it from the first one
        url = chunks[0]["meta"]["source_url"]

        print(f"\nSpecies:  {species_name}")
        print(f"Chunks:   {len(chunks)}")
        print(f"URL:      {url}")

        # Pick a random chunk to preview
        random_chunk = random.choice(chunks)
        chunk_idx    = random_chunk["meta"]["chunk_index"]
        preview      = random_chunk["text"][:120]              # first 120 characters

        print(f"Sample chunk (index {chunk_idx}):")
        print(f"  \"{preview}...\"")
        print("-" * 60)

    print(f"\nTotal species found: {len(species_map)}")


if __name__ == "__main__":
    report_database()

