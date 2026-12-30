import httpx
from django.conf import settings

_model = None


def _local():
    """Load the Hugging Face model once (sentence-transformers). Fails loudly on a mismatch that would spoil results."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer(settings.EMBEDDING_MODEL, device=settings.EMBED_DEVICE)
        dim = m.get_embedding_dimension()
        if dim != settings.EMBED_DIM:
            raise RuntimeError(
                f"{settings.EMBEDDING_MODEL} produces {dim}-dimensional vectors but EMBED_DIM={settings.EMBED_DIM}. "
                "Set EMBED_DIM correctly BEFORE the first migrate (see README)."
            )
        need = max(settings.CHUNK_SIZES) + 32
        limit = getattr(m.tokenizer, "model_max_length", None)
        if limit and limit < 1_000_000:
            if limit < need:
                raise RuntimeError(
                    f"{settings.EMBEDDING_MODEL} accepts only {limit} tokens, but your largest chunk is "
                    f"{max(settings.CHUNK_SIZES)}. It would silently truncate chunks. Pick a model with a longer limit."
                )
        m.max_seq_length = need
        _model = m
    return _model


def embed_texts(texts: list[str], batch: int = 32) -> list[list[float]]:
    if settings.EMBED_BACKEND == "local":
        vecs = _local().encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]
    out: list[list[float]] = []
    with httpx.Client(timeout=120) as c:
        for i in range(0, len(texts), batch):
            r = c.post(
                f"{settings.INFINITY_BASE_URL}/embeddings",
                json={"model": settings.EMBEDDING_MODEL, "input": texts[i:i + batch]},
            )
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            out.extend(d["embedding"] for d in data)
    return out


def embed_query(question: str) -> list[float]:
    return embed_texts([settings.EMBED_QUERY_PREFIX + question])[0]
