import csv

from django.core.management.base import BaseCommand

from kb.models import ExperimentRun

FIELDS = ["id", "batch", "repetition", "question_id", "mode", "llm_model", "embedding_model", "chunk_size", "top_k",
          "retrieval_ms", "generation_ms", "total_ms", "prompt_tokens", "completion_tokens",
          "context_relevance", "faithfulness", "answer_relevance", "correctness_auto", "precision_auto",
          "correctness_human", "faithfulness_human", "precision_human", "error"]


class Command(BaseCommand):
    help = "Export runs to CSV for statistical analysis (SPSS, R, pandas)."

    def add_arguments(self, parser):
        parser.add_argument("--batch")
        parser.add_argument("--out", default="runs.csv")

    def handle(self, *args, **opts):
        qs = ExperimentRun.objects.order_by("id")
        if opts["batch"]:
            qs = qs.filter(batch=opts["batch"])
        with open(opts["out"], "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(FIELDS + ["question", "answer", "retrieved_chunk_ids"])
            for r in qs:
                w.writerow([getattr(r, c) for c in FIELDS] + [
                    r.question_text, r.answer, ";".join(str(c["chunk_id"]) for c in r.retrieved)])
        self.stdout.write(self.style.SUCCESS(f"Wrote {qs.count()} rows to {opts['out']}"))
