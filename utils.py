import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def truncate_text(text: str, max_words: int = 60) -> str:
    words = text.split()                                            # split into words
    if len(words) <= max_words:
        return text                                                 # return as-is if already short
    return " ".join(words[:max_words]) + "..."



def evaluate(query_results: list, ground_truth: dict, model_name: str):
    """
    Evaluates retrieval performance by comparing search results to ground truth.

    For each query, the overall answer is the species that appeared most often
    across the top-k results. A query counts as correct if this overall answer
    matches the expected species. Also reports how many individual top-k slots
    contained the correct species.

    Args:
        query_results: Output from search_texts() — list of query/result dicts.
        ground_truth:  Dict mapping each query string to its expected species.
        model_name:    Display name used in the printed output header.
    """

    print(f"\n{'='*60}")
    print(f"EVALUATION: {model_name}")
    print(f"{'='*60}")

    overall_correct = 0                                                  # counter for correct overall answers

    for entry in query_results:
        query    = entry["query"]
        results  = entry["results"]
        expected = ground_truth[query]

        # Count appearances of each species in top-k
        species_counts = {}
        for r in results:
            species_counts[r["species"]] = species_counts.get(r["species"], 0) + 1  # increment count

        overall_answer = max(species_counts, key=species_counts.get)    # most frequent species = overall answer
        hits = sum(r["species"] == expected for r in results)           # how many ranks had the right species

        overall_correct += (overall_answer == expected)                  # 1 if correct, else 0

        print(f"\nQuery: '{query}'")
        print(f"  Overall answer: {overall_answer}  {'✓' if overall_answer == expected else '✗'}")
        print(f"  Hits in top-{len(results)}: {hits}/{len(results)}")

    print(f"\n  Total correct: {overall_correct}/{len(query_results)}")