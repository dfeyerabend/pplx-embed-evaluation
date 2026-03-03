# Chromadb embedding Comparison: all-MiniLM-L6-v2 vs pplx-embed-v1-0.6B

## Imports & Setup


```python
from sentence_transformers import SentenceTransformer
import chromadb
import numpy as np
from numpy.linalg import norm
import warnings

from config import Config
from utils import truncate_text, evaluate

warnings.filterwarnings("ignore") # suppress model loading warnings

client = chromadb.PersistentClient(Config.DB_PATH) # connect to the persistent ChromaDB on disk
```

    C:\Users\Battlestation\PycharmProjects\00_python-ki-advanced\pplx_soloprojekt\.venv\Lib\site-packages\tqdm\auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm
    


```python
collection_mini = client.get_collection(name="birds_minilm")
collection_pplx = client.get_collection(name="birds_pplx")

# Beide Collections befüllen
print("Loaded Collections")
print(f"Minilm: {collection_mini.count()} entries")
print(f"Pplx: {collection_pplx.count()} entries")
```

    Loaded Collections
    Minilm: 271 entries
    Pplx: 271 entries
    

## Test Queries


```python
queries = Config.TEST_QUERIES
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
    

## Compare chromadb emveddings


```python
def search_chroma(collection, collection_name: str, queries: list, n_results: int = 3) -> list:
    """
    Queries a ChromaDB collection and prints results in the same format as search_texts().

    ChromaDB handles encoding internally via its stored embedding function,
    so no model object is needed here. Distances are converted to similarities
    so results are directly comparable to search_texts() output.

    Args:
        collection:      A ChromaDB collection object with an embedded embedding function.
        collection_name: Display name used in the printed output header.
        queries:         List of natural language search queries.
        n_results:       Number of top results to return per query.

    Returns:
        A list of dicts, one per query: {"query": str, "results": [{"rank", "species", "score"}]}
    """
    print(f"\n{'='*60}")
    print(f"COLLECTION: {collection_name}")
    print(f"{'='*60}")

    query_results = []                                                   # will hold results for all queries

    for query in queries:
        results = collection.query(
            query_texts=[query],
            n_results=n_results
        )

        # ChromaDB returns nested lists — index [0] because we sent one query at a time
        ids       = results["ids"][0]                                    # chunk IDs like "White_stork_26"
        documents = results["documents"][0]                              # the text of each chunk
        distances = results["distances"][0]                              # cosine distance: 0 = identical

        print(f"\nQuery: '{query}'")
        results_list = []
        for rank, (chunk_id, doc, dist) in enumerate(zip(ids, documents, distances)):
            species    = " ".join(chunk_id.split("_")[:-1])             # "White_stork_26" → "White stork"
            similarity = 1 - dist                                        # convert distance to similarity
            short_text = truncate_text(doc, max_words=60)

            print(f"  #{rank+1} Species: {species},  Score: {similarity:.4f}")
            print(f"  Text: {short_text}")
            results_list.append({"rank": rank + 1, "species": species, "score": similarity})

        query_results.append({"query": query, "results": results_list})

    return query_results
```

## Run Chroma Embedding comparison


```python
mini_results = search_chroma(collection_mini, "birds_minilm", queries, 3)
pplx_results = search_chroma(collection_pplx, "birds_pplx", queries, 3)
```

    
    ============================================================
    COLLECTION: birds_minilm
    ============================================================
    

    Loading weights: 100%|██████████| 103/103 [00:00<00:00, 1523.02it/s, Materializing param=pooler.dense.weight]                             
    [1mBertModel LOAD REPORT[0m from: sentence-transformers/all-MiniLM-L6-v2
    Key                     | Status     |  | 
    ------------------------+------------+--+-
    embeddings.position_ids | UNEXPECTED |  | 
    
    [3mNotes:
    - UNEXPECTED[3m	:can be ignored when loading from different task/architecture; not ok if you expect identical arch.[0m
    

    
    Query: 'bird that hunts fish near rivers'
      #1 Species: Common kingfisher,  Score: 0.5532
      Text: belief that it would swing to predict the direction in which the wind would blow. Persecution by anglers and to provide feathers for fishing flies were common in earlier decades, but are now largely a thing of the past. === Feeding === The common kingfisher hunts from a perch 1–2 m (3–7 ft) above the water, on a branch, post...
      #2 Species: Common kingfisher,  Score: 0.5220
      Text: by slow-flowing rivers, in mangrove creeks and in swamps like in Bangladesh. Common kingfishers are important members of ecosystems and good indicators of freshwater community health. The highest densities of breeding birds are found in habitats with clear water, which permits optimal prey visibility, and trees or shrubs on the banks. These habitats have also the highest quality of water,...
      #3 Species: Common blackbird,  Score: 0.4734
      Text: Like other passerine birds, it has a thin high seee alarm call for threats from birds of prey since the sound is rapidly attenuated in vegetation, making the source difficult to locate. The nominate subspecies T. m. merula is known to mimic sounds in the local environment, including the songs of other birds, as well as human-made sounds, such as...
    
    Query: 'nocturnal hunter of small mammals'
      #1 Species: Western barn owl,  Score: 0.5033
      Text: are known from the fossil site of Swartkrans in South Africa dating back to the Early Pleistocene. == Behaviour and ecology == Like most owls, the barn owl is crepuscular to nocturnal, relying on its acute sense of hearing when hunting in complete darkness. It often becomes active shortly before dusk and can be seen during the day when relocating...
      #2 Species: Western barn owl,  Score: 0.4423
      Text: ability to forage among dense foliage or beneath the snow and gives it a wide spread of talons when attacking prey. Studies have shown that an individual barn owl may eat one or more voles (or their equivalent) per night, equivalent to about 23% of the bird's body weight. Excess food is often cached at roosting sites and can be...
      #3 Species: Western barn owl,  Score: 0.4388
      Text: By contrast, in southern Europe and the tropics, the birds seem to be almost exclusively nocturnal, with the few birds that hunt by day being severely mobbed. Barn owls are not particularly territorial but have a home range inside which they forage. For males in Scotland this has a radius of about 1 km (0.6 mi) from the nest site...
    
    Query: 'bird that never lands on the ground'
      #1 Species: Common blackbird,  Score: 0.4518
      Text: while a low-voltage EEG, characteristic of wakefulness, is present in the other. This allows the bird to rest in areas of high predation or during long migratory flights while retaining a degree of alertness. == Status and conservation == The common blackbird has an extensive range, estimated at 32.4 million square kilometres (12.5 million square miles), and a large population,...
      #2 Species: European robin,  Score: 0.4506
      Text: its nest" in London in the film Mary Poppins, but it only occurs in the UK as a very rare vagrant. Some South and Central American Turdus thrushes are also called robins, such as the rufous-collared thrush. The Australian "robin redbreast", more correctly the scarlet robin (Petroica multicolor), is more closely related to crows and jays than it is to...
      #3 Species: Common blackbird,  Score: 0.4430
      Text: Africa, and at 900–1,820 m (2,950–5,970 ft) in peninsular India and Sri Lanka, but the large Himalayan subspecies range much higher, with T. m. maximus breeding at 3,200–4,800 m (10,500–15,700 ft) and remaining above 2,100 m (6,900 ft) even in winter. This widespread species has been recorded as a vagrant in many locations outside of its normal range in Eurasia,...
    
    Query: 'bird that lays eggs in other birds nests'
      #1 Species: Common cuckoo,  Score: 0.6128
      Text: The cuckoo, common cuckoo, European cuckoo or Eurasian cuckoo (Cuculus canorus) is a member of the cuckoo order of birds, Cuculiformes, which includes the roadrunners, the anis and the coucals. This species is a widespread summer migrant to Europe and Asia, and winters in Africa. It is a brood parasite, which means it lays eggs in the nests of other...
      #2 Species: Western barn owl,  Score: 0.6092
      Text: provide better protection for fledglings from inclement weather. No nesting material is used as such but, as the female sits incubating the eggs, she draws in the dry furry material of which her regurgitated pellets are composed, so that by the time the chicks are hatched, they are surrounded by a carpet of shredded pellets. Sometimes other birds such as...
      #3 Species: Common cuckoo,  Score: 0.5893
      Text: in colour. Complete list of common cuckoo's nest-host by Aleksander D. Numerov (2003); names of birds in whose nests cuckoo's eggs and chicks were found more than 10 times (in bold): === Chicks === The naked, altricial chick hatches after 11–13 days. It methodically evicts all host progeny from host nests. It is a much larger bird than its hosts,...
    
    Query: 'small bird with a red chest'
      #1 Species: European robin,  Score: 0.5922
      Text: The European robin (Erithacus rubecula), known simply as the robin or robin redbreast in the British Isles, is a small insectivorous passerine bird belonging to the Old World flycatcher family Muscicapidae. It is found across Europe, as far east as Western Siberia, and as far south as North Africa. It is sedentary in the west and south of its range,...
      #2 Species: White stork,  Score: 0.5277
      Text: flight feathers replaced over the breeding season. Upon hatching, the young white stork is partly covered with short, sparse, whitish down feathers. This early down is replaced about a week later with a denser coat of woolly white down. By three weeks, the young bird acquires black scapulars and flight feathers. On hatching, the chick has pinkish legs, which turn...
      #3 Species: European robin,  Score: 0.5057
      Text: its nest" in London in the film Mary Poppins, but it only occurs in the UK as a very rare vagrant. Some South and Central American Turdus thrushes are also called robins, such as the rufous-collared thrush. The Australian "robin redbreast", more correctly the scarlet robin (Petroica multicolor), is more closely related to crows and jays than it is to...
    
    Query: 'large white bird that migrates to Africa'
      #1 Species: White stork,  Score: 0.6590
      Text: The white stork (Ciconia ciconia) is a large bird in the stork family, Ciconiidae. Its plumage is mainly white, with black on the bird's wings. Adults have long red legs and long pointed red beaks, and measure on average 100–115 cm (39–45 in) from beak tip to end of tail, with a 155–215 cm (61–85 in) wingspan. The two subspecies,...
      #2 Species: White stork,  Score: 0.6037
      Text: population concentrated in Poland, as well as parts of western Asia. The asiatica population of about 1450 birds is restricted to a region in central Asia between the Aral Sea and Xinjiang in western China. The Xinjiang population is believed to have become extinct around 1980. Migration routes extend the range of this species into many parts of Africa and...
      #3 Species: White stork,  Score: 0.5793
      Text: rituals. Their preening and posture saw them linked with the attribute of self-conceit. Children of African American slaves were sometimes told that storks brought white babies, while black babies were born from buzzard eggs. == See also == Klepetan and Malena == Notes == == Citations == == Works cited == Cramp, Stanley, ed. (1977). Handbook of the Birds of...
    
    Query: 'bird known for its singing in gardens'
      #1 Species: Common blackbird,  Score: 0.5470
      Text: the UK. == In popular culture == In Classical Greek folklore, the common blackbird was regarded as a sacred yet destructive bird, and it was said that it would die if it consumed pomegranates. Like many other small birds, it has in the past been trapped in rural areas at its night roosts as an easily available addition to the...
      #2 Species: Common blackbird,  Score: 0.5180
      Text: Like other passerine birds, it has a thin high seee alarm call for threats from birds of prey since the sound is rapidly attenuated in vegetation, making the source difficult to locate. The nominate subspecies T. m. merula is known to mimic sounds in the local environment, including the songs of other birds, as well as human-made sounds, such as...
      #3 Species: Common cuckoo,  Score: 0.4805
      Text: as much as the oldest man can remember."' On Hearing the First Cuckoo in Spring is a symphonic poem from Norway composed for orchestra by Frederick Delius. Two English folk songs feature cuckoos. One usually called The Cuckoo starts: The cuckoo is a fine bird and she sings as she flies, She brings us good tidings, she tells us no...
    
    ============================================================
    COLLECTION: birds_pplx
    ============================================================
    

    Loading weights: 100%|██████████| 310/310 [00:00<00:00, 1333.00it/s, Materializing param=norm.weight]                              
    

    
    Query: 'bird that hunts fish near rivers'
      #1 Species: Common kingfisher,  Score: 0.4953
      Text: belief that it would swing to predict the direction in which the wind would blow. Persecution by anglers and to provide feathers for fishing flies were common in earlier decades, but are now largely a thing of the past. === Feeding === The common kingfisher hunts from a perch 1–2 m (3–7 ft) above the water, on a branch, post...
      #2 Species: Common kingfisher,  Score: 0.4790
      Text: The common kingfisher (Alcedo atthis), also known as the Eurasian kingfisher and river kingfisher, is a small kingfisher with seven subspecies recognized within its wide distribution across Eurasia and North Africa. It is resident in much of its range, but migrates from areas where rivers freeze in winter. This sparrow-sized bird has the typical short-tailed, large-headed kingfisher profile; it has...
      #3 Species: White stork,  Score: 0.4494
      Text: eat bird eggs and young birds, fish, molluscs, crustaceans and scorpions. They hunt mainly during the day, swallowing small prey whole, but killing and breaking apart larger prey before swallowing. Rubber bands are mistaken for earthworms and consumed, occasionally resulting in fatal blockage of the digestive tract. Birds returning to Latvia during spring have been shown to locate their prey,...
    
    Query: 'nocturnal hunter of small mammals'
      #1 Species: Western barn owl,  Score: 0.3329
      Text: are known from the fossil site of Swartkrans in South Africa dating back to the Early Pleistocene. == Behaviour and ecology == Like most owls, the barn owl is crepuscular to nocturnal, relying on its acute sense of hearing when hunting in complete darkness. It often becomes active shortly before dusk and can be seen during the day when relocating...
      #2 Species: Western barn owl,  Score: 0.3194
      Text: the source in azimuth but fails to do so in elevation. Hunting nocturnally or crepuscularly, this bird can target its prey and dive to the ground, penetrating its talons through snow, grass or brush to seize small creatures with deadly accuracy. Compared to other owls of similar size, the barn owl has a much higher metabolic rate, requiring relatively more...
      #3 Species: Western barn owl,  Score: 0.3125
      Text: ability to forage among dense foliage or beneath the snow and gives it a wide spread of talons when attacking prey. Studies have shown that an individual barn owl may eat one or more voles (or their equivalent) per night, equivalent to about 23% of the bird's body weight. Excess food is often cached at roosting sites and can be...
    
    Query: 'bird that never lands on the ground'
      #1 Species: Common swift,  Score: 0.4062
      Text: on the wing. Some individuals go 10 months without landing. No other bird spends as much of its life in flight. Contrary to common belief, swifts can take flight from level ground. Their maximum horizontal flying speed is 111.6 km/h (69.3 mph) Over a lifetime they can cover millions of kilometers. Feeding parties can be very large in insect-rich areas,...
      #2 Species: Common swift,  Score: 0.3983
      Text: The common swift (Apus apus) is a medium-sized bird, superficially similar to the barn swallow or house martin but somewhat larger, though not stemming from those passerine species, being in the order Apodiformes. The resemblances between the groups are due to convergent evolution, reflecting similar contextual development. The swifts' nearest relatives are the New World hummingbirds and the Southeast Asian...
      #3 Species: Common blackbird,  Score: 0.3869
      Text: As long as there is food available in winter, both male and females will remain in the territory throughout the year, although they will occupy different areas. Migrants are more sociable, travelling in small flocks and feeding in loose groups in their wintering grounds. The flight of migrating birds comprises bursts of rapid wing beats interspersed with level or diving...
    
    Query: 'bird that lays eggs in other birds nests'
      #1 Species: Common cuckoo,  Score: 0.5122
      Text: being a specialty of preference. It also occasionally eats eggs and chicks. == Breeding == The common cuckoo is an obligate brood parasite; it lays its eggs in the nests of other birds. Hatched cuckoo chicks may push host eggs out of the nest or be raised alongside the host's chicks. A female may visit up to 50 nests during...
      #2 Species: Common cuckoo,  Score: 0.4929
      Text: The cuckoo, common cuckoo, European cuckoo or Eurasian cuckoo (Cuculus canorus) is a member of the cuckoo order of birds, Cuculiformes, which includes the roadrunners, the anis and the coucals. This species is a widespread summer migrant to Europe and Asia, and winters in Africa. It is a brood parasite, which means it lays eggs in the nests of other...
      #3 Species: Common cuckoo,  Score: 0.4795
      Text: the great reed warbler eggs and those of other cuckoos. It was found that nests close to cuckoo perches were most vulnerable: multiple parasitised nests were closest to the vantage points, and unparasitised nests were farthest away. Nearly all the nests "in close vicinity" to the vantage points were parasitised. More visible nests were more likely to be selected by...
    
    Query: 'small bird with a red chest'
      #1 Species: European robin,  Score: 0.4957
      Text: The European robin (Erithacus rubecula), known simply as the robin or robin redbreast in the British Isles, is a small insectivorous passerine bird belonging to the Old World flycatcher family Muscicapidae. It is found across Europe, as far east as Western Siberia, and as far south as North Africa. It is sedentary in the west and south of its range,...
      #2 Species: European robin,  Score: 0.3969
      Text: its nest" in London in the film Mary Poppins, but it only occurs in the UK as a very rare vagrant. Some South and Central American Turdus thrushes are also called robins, such as the rufous-collared thrush. The Australian "robin redbreast", more correctly the scarlet robin (Petroica multicolor), is more closely related to crows and jays than it is to...
      #3 Species: European robin,  Score: 0.3913
      Text: a diminutive of the name Robert. The term robin is also applied to some birds in other families with red or orange breasts. These include the American robin (Turdus migratorius, a thrush) and the Australasian robins of the family Petroicidae, the relationships of which are unclear. Other older English names for the bird include ruddock and robinet. In American literature...
    
    Query: 'large white bird that migrates to Africa'
      #1 Species: White stork,  Score: 0.5569
      Text: The white stork (Ciconia ciconia) is a large bird in the stork family, Ciconiidae. Its plumage is mainly white, with black on the bird's wings. Adults have long red legs and long pointed red beaks, and measure on average 100–115 cm (39–45 in) from beak tip to end of tail, with a 155–215 cm (61–85 in) wingspan. The two subspecies,...
      #2 Species: White stork,  Score: 0.5276
      Text: m (10,800 ft)). Long flights over water may occasionally be undertaken. A young white stork ringed at the nest in Denmark subsequently appeared in England, where it spent some days before moving on. It was later seen flying over St Mary's, Isles of Scilly, and arrived in a poor condition in Madeira three days later. That island is 500 km...
      #3 Species: White stork,  Score: 0.5264
      Text: ==== White storks fly south from their summer breeding grounds in Europe in August and September, heading for Africa. There, they spend the winter in savannah from Kenya and Uganda south to the Cape Province of South Africa. In these areas, they congregate in large flocks which may exceed a thousand individuals. Some diverge westwards into western Sudan and Chad,...
    
    Query: 'bird known for its singing in gardens'
      #1 Species: Common blackbird,  Score: 0.4292
      Text: weather in order to establish a territory. This is followed in late March by the adult male. The male's song is a varied, melodious, low-pitched fluted warble sung from trees, rooftops and other elevated perches mainly in the period from March to June, sometimes into the beginning of July. It has a number of other calls, including an aggressive seee,...
      #2 Species: Common blackbird,  Score: 0.4078
      Text: Like other passerine birds, it has a thin high seee alarm call for threats from birds of prey since the sound is rapidly attenuated in vegetation, making the source difficult to locate. The nominate subspecies T. m. merula is known to mimic sounds in the local environment, including the songs of other birds, as well as human-made sounds, such as...
      #3 Species: Great tit,  Score: 0.3974
      Text: bill temperature dropped, and once food availably was increased, bill temperatures gradually returned to normal. Vasoconstriction of blood vessels in the bill not only serves as an energy saving mechanism, but also reduces the amount of heat transferred from core body tissues to the skin (via cutaneous vasodilation), which, in turn, reduces heat loss rate by lowering skin temperature relative...
    

## Evaluate Results


```python
evaluate(mini_results, ground_truth, "MiniLM")
evaluate(pplx_results, ground_truth, "pplx-embed")
```

    
    ============================================================
    EVALUATION: MiniLM
    ============================================================
    
    Query: 'bird that hunts fish near rivers'
      Overall answer: Common kingfisher  ✓
      Hits in top-3: 2/3
    
    Query: 'nocturnal hunter of small mammals'
      Overall answer: Western barn owl  ✓
      Hits in top-3: 3/3
    
    Query: 'bird that never lands on the ground'
      Overall answer: Common blackbird  ✗
      Hits in top-3: 0/3
    
    Query: 'bird that lays eggs in other birds nests'
      Overall answer: Common cuckoo  ✓
      Hits in top-3: 2/3
    
    Query: 'small bird with a red chest'
      Overall answer: European robin  ✓
      Hits in top-3: 2/3
    
    Query: 'large white bird that migrates to Africa'
      Overall answer: White stork  ✓
      Hits in top-3: 3/3
    
    Query: 'bird known for its singing in gardens'
      Overall answer: Common blackbird  ✓
      Hits in top-3: 2/3
    
      Total correct: 6/7
    
    ============================================================
    EVALUATION: pplx-embed
    ============================================================
    
    Query: 'bird that hunts fish near rivers'
      Overall answer: Common kingfisher  ✓
      Hits in top-3: 2/3
    
    Query: 'nocturnal hunter of small mammals'
      Overall answer: Western barn owl  ✓
      Hits in top-3: 3/3
    
    Query: 'bird that never lands on the ground'
      Overall answer: Common swift  ✓
      Hits in top-3: 2/3
    
    Query: 'bird that lays eggs in other birds nests'
      Overall answer: Common cuckoo  ✓
      Hits in top-3: 3/3
    
    Query: 'small bird with a red chest'
      Overall answer: European robin  ✓
      Hits in top-3: 3/3
    
    Query: 'large white bird that migrates to Africa'
      Overall answer: White stork  ✓
      Hits in top-3: 3/3
    
    Query: 'bird known for its singing in gardens'
      Overall answer: Common blackbird  ✓
      Hits in top-3: 2/3
    
      Total correct: 7/7
    

## Final Results

**Should MiniLM be exchanged for pplx-embed in a real use case?**
- Yes. The test showed that pplx-embed scored 7/7 queries correctly versus MiniLM's 6/7. The difference only occurred for the hardest semantic query ("bird that never lands on the ground" → Common swift)
- The larger embedding space (1024 vs 384 dimensions) gives the model more room to separate semantically distinct concepts.

- The practical case for switching is also strong: the model swap required exactly one line of code change. The chunking, database structure, querying logic, and evaluation  pipeline were completely unchanged

- The only real cost is infrastructure: pplx-embed is larger and therefore takes longer to load than MiniLM. For resource-sensitive use cases, MiniLM remains a reasonable choice given how close the results were on this dataset.
