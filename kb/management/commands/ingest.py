from pathlib import Path

from django.core.files import File
from django.core.management.base import BaseCommand

from kb.models import Document
from kb.services.ingest import ingest_document


class Command(BaseCommand):
    help = "Index PDF/TXT/MD files at every chunk size: manage.py ingest file1.pdf file2.txt [--sizes 250 500]"

    def add_arguments(self, parser):
        parser.add_argument("paths", nargs="+")
        parser.add_argument("--sizes", nargs="*", type=int)

    def handle(self, *args, **opts):
        for p in opts["paths"]:
            path = Path(p)
            with path.open("rb") as fh:
                doc = Document.objects.create(title=path.stem, file=File(fh, name=path.name))
            counts = ingest_document(doc, opts["sizes"])
            self.stdout.write(self.style.SUCCESS(f"{path.name}: {counts}"))
