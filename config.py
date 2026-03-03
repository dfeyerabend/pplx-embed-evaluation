"""
Zentrale Konfiguration — Single Source of Truth.
Alle Pfade, Namen, Parameter an EINER Stelle.
"""


class Config:
    # ChromaDB
    DB_PATH = "./bird_database"
    COLLECTION_NAMES = ["birds_minilm", "birds_pplx"]

    # Search
    DEFAULT_QUERY = "A bird that is parasitic" # Cuckoo
    DEFAULT_TOP_K = 3
    MAX_TOP_K = 10

    TEST_QUERIES = [
        "bird that hunts fish near rivers",
        "nocturnal hunter of small mammals",
        "bird that never lands on the ground",
        "bird that lays eggs in other birds nests",
        "small bird with a red chest",
        "large white bird that migrates to Africa",
        "bird known for its singing in gardens",
    ]

    GROUND_TRUTH = {
        "bird that hunts fish near rivers": "Common kingfisher",
        "nocturnal hunter of small mammals": "Western barn owl",
        "bird that never lands on the ground": "Common swift",
        "bird that lays eggs in other birds nests": "Common cuckoo",
        "small bird with a red chest": "European robin",
        "large white bird that migrates to Africa": "White stork",
        "bird known for its singing in gardens": "Common blackbird",
    }
