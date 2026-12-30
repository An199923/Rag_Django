import csv

from django.core.management.base import BaseCommand

from kb.models import Question


class Command(BaseCommand):
    help = "Load questions from CSV with columns: question,reference_answer"

    def add_arguments(self, parser):
        parser.add_argument("csv_path")

    def handle(self, *args, **opts):
        n = 0
        with open(opts["csv_path"], newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                q = (row.get("question") or "").strip()
                if q:
                    Question.objects.create(text=q, reference_answer=(row.get("reference_answer") or "").strip())
                    n += 1
        self.stdout.write(self.style.SUCCESS(f"Loaded {n} questions"))
