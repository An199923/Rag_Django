"""Token counting. Chunk sizes are measured in tokens of the Qwen3 tokenizer."""
import re

from django.conf import settings

_tok = None


class _Hf:
    def __init__(self, t):
        self.t = t

    def encode(self, text):
        return self.t.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=True)


class _Approx:
    """Whitespace 'tokens'. Only for testing, never for the real experiments."""

    def encode(self, text):
        return re.findall(r"\S+\s*", text)

    def decode(self, toks):
        return "".join(toks)


def get_tokenizer():
    global _tok
    if _tok is not None:
        return _tok
    try:
        from transformers import AutoTokenizer

        _tok = _Hf(AutoTokenizer.from_pretrained(settings.TOKENIZER_NAME))
    except Exception as e:
        if not settings.ALLOW_TOKENIZER_FALLBACK:
            raise RuntimeError(
                f"Could not load tokenizer '{settings.TOKENIZER_NAME}': {e}. "
                "Set TOKENIZER_NAME to the Qwen3 tokenizer (HF id or local folder). "
                "Chunk sizes must be measured in real tokens for valid results."
            )
        _tok = _Approx()
    return _tok


def count_tokens(text: str) -> int:
    return len(get_tokenizer().encode(text))
