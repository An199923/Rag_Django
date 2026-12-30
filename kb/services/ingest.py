from django.conf import settings
from django.db import transaction

from ..models import Chunk, Document
from . import embed
from .chunking import chunk_text
from .extract import extract_text


def ingest_document(doc: Document, sizes: list[int] | None = None) -> dict[int, int]:
    """Extract, chunk at every size, embed and store. Safe to re-run. Returns {size: n_chunks}."""
    sizes = sizes or settings.CHUNK_SIZES
    text = extract_text(doc.file.path)
    doc.n_chars = len(text)
    doc.save(update_fields=["n_chars"])

    counts = {}
    for size in sizes:
        overlap = round(size * settings.OVERLAP_RATIO)
        pieces = chunk_text(text, size, overlap)
        vectors = embed.embed_texts([p for p, _ in pieces])
        rows = [
            Chunk(document=doc, chunk_size=size, overlap=overlap, position=i,
                  text=t, token_count=n, embedding=v)
            for i, ((t, n), v) in enumerate(zip(pieces, vectors))
        ]
        with transaction.atomic():
            Chunk.objects.filter(document=doc, chunk_size=size).delete()
            Chunk.objects.bulk_create(rows, batch_size=200)
        counts[size] = len(rows)
    return counts
