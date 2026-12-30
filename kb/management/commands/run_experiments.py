from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from kb.models import Question
from kb.services import rag


def build_conditions(design: str, include_llm: bool):
    ds, dk = settings.DEFAULT_CHUNK_SIZE, settings.DEFAULT_TOP_K
    conds = [("llm", None, None)] if include_llm else []
    if design == "factorial":
        conds += [("rag", s, k) for s in settings.CHUNK_SIZES for k in settings.TOP_K_VALUES]
    else:  # one-at-a-time, as in the proposal: baseline, vary chunk size, vary Top-K
        conds.append(("rag", ds, dk))
        conds += [("rag", s, dk) for s in settings.CHUNK_SIZES if s != ds]
        conds += [("rag", ds, k) for k in settings.TOP_K_VALUES if k != dk]
    return conds


class Command(BaseCommand):
    help = "Run every experimental condition on every question and log the results."

    def add_arguments(self, parser):
        parser.add_argument("--batch", required=True, help="Label for this experiment batch")
        parser.add_argument("--reps", type=int, default=1)
        parser.add_argument("--design", choices=["one-at-a-time", "factorial"], default="one-at-a-time")
        parser.add_argument("--skip-llm-only", action="store_true")
        parser.add_argument("--questions", nargs="*", type=int, help="Question ids (default: all)")

    def handle(self, *args, **opts):
        qs = Question.objects.order_by("id")
        if opts["questions"]:
            qs = qs.filter(id__in=opts["questions"])
        questions = list(qs)
        if not questions:
            raise CommandError("No questions found. Add them in the admin or use load_questions.")
        conds = build_conditions(opts["design"], not opts["skip_llm_only"])
        total = len(questions) * len(conds) * opts["reps"]
        self.stdout.write(f"{len(questions)} questions × {len(conds)} conditions × {opts['reps']} reps = {total} runs")

        done = failed = 0
        for rep in range(1, opts["reps"] + 1):
            for q in questions:
                for mode, size, k in conds:  # conditions interleaved per question to spread any load drift
                    run = rag.answer(q.text, mode, size, k, question=q, batch=opts["batch"], repetition=rep)
                    done += 1
                    failed += bool(run.error)
                    self.stdout.write(f"[{done}/{total}] q{q.id} {mode} size={size} k={k} "
                                      f"{run.total_ms:.0f}ms {'ERROR ' + run.error if run.error else 'ok'}")
        self.stdout.write(self.style.SUCCESS(f"Finished: {done - failed} ok, {failed} failed. Batch '{opts['batch']}'"))
