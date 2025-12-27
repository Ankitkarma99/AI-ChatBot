from langchain.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain.docstore.document import Document

# Vector embedding model
_embedder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# Knowledge — same content as original but stored more cleanly
_garden_notes = [
    ("Tomato Planting Guide",
     "Tomatoes grow best in warm climates with full sunlight. Soil pH 6.0–6.8 is ideal. "
     "Use 10-10-10 fertilizer every two weeks for strong growth."),

    ("Spinach Growing Tips",
     "Spinach prefers cool weather. Plant during spring or fall. Keep soil moist and "
     "harvest when leaves are 4–6 inches long."),

    ("Neem Oil Benefits",
     "Neem oil works as an organic pesticide effective against aphids, mites, whiteflies. "
     "Mix 2 tbsp oil + 1 litre water and spray weekly."),

    ("Aloe Vera Care",
     "Aloe grows best in indirect light with sandy soil. Water deeply yet infrequently "
     "every 2–3 weeks depending on temperature."),

    ("Composting Basics",
     "Compost is made from greens (scraps) + browns (dry leaves). Turn weekly to "
     "accelerate decomposition."),

    ("Watering Lawn",
     "Lawns usually require about 1 inch water weekly. Water early morning to reduce "
     "evaporation and fungal infection."),

    ("Rose Pruning",
     "Prune in early spring. Remove weak or dead branches. Cut slightly above an "
     "outward-facing bud."),

    ("Indoor Herbs",
     "Basil, mint, parsley grow well indoors near windows. Well-draining pots required. "
     "Avoid excess watering."),

    ("Organic Pest Control",
     "Use neem spray, companion plants, row covers. Regular inspection prevents "
     "infestations early."),

    ("Mulching Benefits",
     "Mulch maintains moisture, reduces weeds, and stabilizes soil temperature. Organic "
     "mulch decomposes and enriches soil over time."),

    ("Succulent Guide",
     "Succulents need ~6 hrs indirect sun daily. Use cactus soil mix. Water only once "
     "soil turns dry."),

    ("Container Gardening",
     "Use pots with drainage holes. Choose compact varieties. Water more frequently than "
     "ground beds. Fertilize every 4–6 weeks."),

    ("Carrot Sowing",
     "Carrots prefer cool seasons & loose soil. Sow 2–3 weeks before last frost. Thin "
     "plants to 2 inches spacing."),

    ("Powdery Mildew Cure",
     "White spots on leaves = mildew. Remove infected leaves then spray mix: "
     "1 tbsp baking soda + 1/2 tsp soap + 1L water."),

    ("Transplanting Seedlings",
     "Harden plants gradually outdoors for 1 week. Transplant evenings/cloudy days "
     "to reduce transplant shock."),

    ("Shade-Friendly Plants",
     "Begonias, ferns, hostas thrive in shade. Maintain drainage & avoid overwatering."),

    ("How to Build Bed",
     "Remove weeds, test soil, add compost. Raised beds improve drainage & nutrient control."),

    ("Epsom Salt Usage",
     "Magnesium source — use monthly 1 tbsp per gallon on tomatoes/roses/peppers."),

    ("Harvesting Herbs",
     "Cut herbs after morning dew. Trim above leaf-nodes to grow back bushier."),

    ("Garden in Winter",
     "Remove dead vegetation. Add mulch layer. Cover delicate perennials. Clean & store tools."
     ),
]

# Convert all entries → LangChain Document format
_docs = [Document(page_content=text, metadata={"topic": title})
         for title, text in _garden_notes]

# Build searchable FAISS vector DB
vector_store = FAISS.from_documents(_docs, _embedder)


# Utility: standalone retriever function (optional use in other scripts)
def get_retriever():
    """Returns retriever instance for external querying."""
    return vector_store.as_retriever()

