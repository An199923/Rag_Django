import time

from pgvector.django import CosineDistance

from ..models import Chunk
from . import embed


def retrieve(question: str, chunk_size: int, top_k: int) -> tuple[list[dict], float]:
    """Cosine-similarity search with pgvector. Returns (chunks, milliseconds incl. query embedding)."""
    t0 = time.perf_counter()
    vec = embed.embed_query(question)
    qs = (
        Chunk.objects.filter(chunk_size=chunk_size)
        .annotate(distance=CosineDistance("embedding", vec))
        .order_by("distance")
        .select_related("document")[:top_k]
    )
    results = [
        {
            "chunk_id": c.id,
            "document": c.document.title,
            "position": c.position,
            "score": round(1 - float(c.distance), 4),  # cosine similarity
            "text": c.text,
        }
        for c in qs
    ]
    return results, (time.perf_counter() - t0) * 1000
