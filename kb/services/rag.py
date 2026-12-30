import time

from django.conf import settings

from ..models import ExperimentRun
from . import llm, retrieval

SYSTEM_PROMPT = "You are a question-answering assistant. Answer the user's question accurately and concisely."


def build_messages(question: str, chunks: list[dict] | None) -> list[dict]:
    """Same system prompt in both modes; the user message differs only by the context block."""
    if chunks is None:  # LLM-only
        user = f"Answer the question.\n\nQuestion: {question}"
    else:
        ctx = "\n\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(chunks))
        user = (
            "Use the context below to answer the question. "
            "If the context does not contain the answer, say you do not know.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {question}"
        )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def answer(question_text: str, mode: str, chunk_size: int | None = None, top_k: int | None = None,
           question=None, batch: str = "", repetition: int = 1) -> ExperimentRun:
    """Run one experimental condition and log everything. Never raises: errors are stored on the run."""
    run = ExperimentRun(
        batch=batch, question=question, question_text=question_text, mode=mode,
        chunk_size=chunk_size if mode == "rag" else None,
        top_k=top_k if mode == "rag" else None, repetition=repetition,
        llm_model=settings.LLM_MODEL, embedding_model=settings.EMBEDDING_MODEL if mode == "rag" else "",
    )
    t_start = time.perf_counter()
    try:
        chunks = None
        if mode == "rag":
            chunks, run.retrieval_ms = retrieval.retrieve(question_text, chunk_size, top_k)
            run.retrieved = chunks
        text, usage, run.generation_ms = llm.chat(build_messages(question_text, chunks))
        run.answer = text
        run.prompt_tokens = usage.get("prompt_tokens")
        run.completion_tokens = usage.get("completion_tokens")
    except Exception as e:
        run.error = f"{type(e).__name__}: {e}"
    run.total_ms = (time.perf_counter() - t_start) * 1000
    run.save()
    return run
