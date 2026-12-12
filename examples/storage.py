"""Exercise filesystem and Qdrant primitives with isolated example data."""
import sys
from uuid import uuid4

from multimodal_rag.core.config import Settings
from multimodal_rag.core.models import Embedding, EmbeddingProfile, Evidence, stable_id
from multimodal_rag.core.storage.assets import AssetStore
from multimodal_rag.core.storage.qdrant import VectorStore

settings = Settings.load()
source_id = str(uuid4())
mode = sys.argv[1] if len(sys.argv) > 1 else "synthetic"
space = {"synthetic": "text", "--real": "text", "--code": "code", "--visual": "visual"}[mode]
item = Evidence(stable_id(source_id, "sample"), source_id,
                "image" if space == "visual" else space, "Example evidence" if space != "visual" else None)
assets = AssetStore(settings.data_root)
item.asset = assets.write(f"assets/{item.id}.txt", b"Example asset")
assert assets.read(item.asset) == b"Example asset"

if mode == "--real":
    from multimodal_rag.core.embeddings.text import TextEncoder
    from multimodal_rag.core.embeddings.sparse import SparseEncoder

    encoder = TextEncoder()
    dense = encoder.documents([item.content])[0]
    query = encoder.query("example evidence")
    sparse = SparseEncoder().documents([item.content])[0]
    namespace = "part1_real_smoke"
elif mode == "--code":
    from multimodal_rag.core.embeddings.code import CodeEncoder
    from multimodal_rag.core.embeddings.sparse import SparseEncoder

    item.content = "def example(): return 1"
    encoder = CodeEncoder()
    dense = encoder.documents([item.content])[0]
    query = encoder.query("example function")
    sparse = SparseEncoder().documents([item.content])[0]
    namespace = "part1_code_smoke"
elif mode == "--visual":
    from PIL import Image
    from multimodal_rag.core.embeddings.visual import VisualEncoder

    encoder = VisualEncoder()
    dense = encoder.document(Image.new("RGB", (400, 500), "white"))
    query = encoder.query("a white page")
    sparse = None
    namespace = "part1_visual_smoke"
else:
    dense = Embedding(EmbeddingProfile("example", "1", "text", 3), [1.0, 0.0, 0.0])
    sparse = Embedding(EmbeddingProfile("example-bm25", "1", "sparse", 0, {"idf": "qdrant"}), [1.0], [42])
    query = dense
    namespace = "part1_example"
reference = assets.save_evidence(item)
assert assets.read_evidence(reference) == item
store = VectorStore(settings.qdrant_url, namespace)
store.upsert(item, dense, sparse)
assert store.read(space, item.id)
assert store.by_source(space, source_id)[0]
hits = store.client.query_points(store.collection(space), query=query.values, using=space, limit=1).points
assert hits and str(hits[0].id) == item.id
store.delete_source(space, source_id)
assert not store.read(space, item.id)
print(space, "asset and Qdrant round-trip succeeded")
