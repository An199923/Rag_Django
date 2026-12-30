from .tokenizer import get_tokenizer


def chunk_text(text: str, size: int, overlap: int) -> list[tuple[str, int]]:
    """Split into windows of `size` tokens with `overlap` tokens shared. Returns [(text, n_tokens)]."""
    tok = get_tokenizer()
    ids = tok.encode(text)
    step = max(size - overlap, 1)
    out = []
    for start in range(0, len(ids), step):
        window = ids[start:start + size]
        if not window:
            break
        s = tok.decode(window).strip()
        if s:
            out.append((s, len(window)))
        if start + size >= len(ids):
            break
    return out
