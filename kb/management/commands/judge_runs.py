from django.core.management.base import BaseCommand

from kb.models import ExperimentRun
from kb.services.judge import judge_run


class Command(BaseCommand):
    help = "Score runs automatically (faithfulness, answer/context relevance, correctness, precision)."

    def add_arguments(self, parser):
        parser.add_argument("--batch", required=True)
        parser.add_argument("--redo", action="store_true", help="Re-score runs that already have scores")

    def handle(self, *args, **opts):
        runs = ExperimentRun.objects.filter(batch=opts["batch"], error="").exclude(answer="")
        if not opts["redo"]:
            runs = runs.filter(faithfulness__isnull=True)
        runs = list(runs)
        for i, run in enumerate(runs, 1):
            try:
                judge_run(run)
                self.stdout.write(f"[{i}/{len(runs)}] run {run.id} scored")
            except Exception as e:
                self.stderr.write(f"[{i}/{len(runs)}] run {run.id} failed: {e}")
        self.stdout.write(self.style.SUCCESS("Done"))
