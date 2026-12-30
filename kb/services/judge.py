"""Automated scoring with the same vLLM model as judge (RAGAS/ARES-style, simplified).
Caveat: a model judging its own answers is biased; compare with the human scores before trusting it."""
import json
import re

from django.conf import settings

from ..models import ExperimentRun
from . import llm, retrieval

JUDGE_SYSTEM = "You are a strict evaluator. Reply with JSON only, no other text."


def _ask(prompt: str) -> dict:
    text, _, _ = llm.chat(
        [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
        max_tokens=200, temperature=0,
    )
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"Judge returned no JSON: {text[:100]}")
    return json.loads(m.group(0))


def _score(prompt: str) -> float:
    return float(_ask(prompt)["score"])


def _fmt(chunks: list[str]) -> str:
    return "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(chunks))


def evidence_for(run: ExperimentRun) -> list[str]:
    """RAG runs: the chunks actually supplied. LLM-only runs: the reference answer plus the
    default-configuration retrieval, so both conditions are checked against the same source material."""
    if run.mode == "rag":
        return [c["text"] for c in run.retrieved]
    ev = []
    if run.question and run.question.reference_answer:
        ev.append("Reference answer: " + run.question.reference_answer)
    chunks, _ = retrieval.retrieve(run.question_text, settings.DEFAULT_CHUNK_SIZE, settings.DEFAULT_TOP_K)
    return ev + [c["text"] for c in chunks]


def judge_run(run: ExperimentRun) -> None:
    q, a = run.question_text, run.answer
    if run.error or not a:
        return
    evidence = evidence_for(run)

    run.faithfulness = _score(
        'Rate from 1 to 5 how well every claim in the ANSWER is supported by the EVIDENCE '
        '(1 = mostly unsupported or contradicted, 5 = fully supported). Reply {"score": <number>}.\n\n'
        f"EVIDENCE:\n{_fmt(evidence)}\n\nANSWER:\n{a}"
    )
    run.answer_relevance = _score(
        'Rate from 1 to 5 how directly the ANSWER addresses the QUESTION '
        '(1 = off-topic, 5 = fully on point). Reply {"score": <number>}.\n\n'
        f"QUESTION:\n{q}\n\nANSWER:\n{a}"
    )
    if run.question and run.question.reference_answer:
        run.correctness_auto = _score(
            'Rate from 1 to 5 how well the ANSWER agrees with the REFERENCE answer '
            '(1 = wrong, 5 = equivalent). Reply {"score": <number>}.\n\n'
            f"QUESTION:\n{q}\n\nREFERENCE:\n{run.question.reference_answer}\n\nANSWER:\n{a}"
        )
    if run.mode == "rag" and run.retrieved:
        texts = [c["text"] for c in run.retrieved]
        run.context_relevance = _score(
            'Rate from 1 to 5 how relevant the CONTEXT passages are for answering the QUESTION '
            '(1 = irrelevant, 5 = highly relevant). Reply {"score": <number>}.\n\n'
            f"QUESTION:\n{q}\n\nCONTEXT:\n{_fmt(texts)}"
        )
        labels = _ask(
            f'For each of the {len(texts)} numbered passages, answer 1 if it is relevant to the QUESTION '
            'and 0 if not. Reply {"labels": [<0 or 1>, ...]} with exactly one entry per passage.\n\n'
            f"QUESTION:\n{q}\n\nPASSAGES:\n{_fmt(texts)}"
        )["labels"]
        if len(labels) == len(texts):
            run.precision_auto = sum(int(x) for x in labels) / len(labels)
    run.save()
