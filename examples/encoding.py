"""Run document and query encoders independently inside the app container."""
from PIL import Image
import sys
import torch

from multimodal_rag.core.embeddings.text import TextEncoder
from multimodal_rag.core.embeddings.code import CodeEncoder
from multimodal_rag.core.embeddings.sparse import SparseEncoder
from multimodal_rag.core.embeddings.visual import VisualEncoder

selected = sys.argv[1] if len(sys.argv) > 1 else "all"
encoders = {
    "text": (TextEncoder, "A table lists measured performance."),
    "code": (CodeEncoder, "def add(a, b): return a + b"),
    "sparse": (SparseEncoder, "A table lists measured performance."),
}
for name, (encoder_type, document) in encoders.items():
    if selected not in ("all", name):
        continue
    encoder = encoder_type()
    item = encoder.documents([document])[0]
    query = encoder.query("performance table")
    print(item.profile.model, len(item.values), len(query.values))

if selected in ("all", "visual"):
    visual = VisualEncoder()
    torch.cuda.reset_peak_memory_stats()
    page = visual.document(Image.new("RGB", (400, 500), "white"))
    query = visual.query("a white page")
    print(page.profile, len(page.values), len(query.values))
    print("peak GPU memory MiB", round(torch.cuda.max_memory_allocated() / 1024**2))
