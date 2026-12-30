import json
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.db.models import Count
from django.http import JsonResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from .models import Chunk, Document
from .services import rag
from .services.ingest import ingest_document


@login_required
def chat(request):
    return render(request, "kb/chat.html", {
        "chunk_sizes": settings.CHUNK_SIZES,
        "top_ks": settings.TOP_K_VALUES,
        "default_size": settings.DEFAULT_CHUNK_SIZE,
        "default_k": settings.DEFAULT_TOP_K,
    })


@login_required
@require_POST
def ask(request):
    try:
        body = json.loads(request.body)
        question = str(body["question"]).strip()
        mode = body.get("mode", "rag")
        size = int(body.get("chunk_size", settings.DEFAULT_CHUNK_SIZE))
        k = int(body.get("top_k", settings.DEFAULT_TOP_K))
    except (KeyError, ValueError, TypeError):
        return JsonResponse({"error": "Bad request"}, status=400)
    if not question or mode not in ("rag", "llm") or size not in settings.CHUNK_SIZES or not 1 <= k <= 20:
        return JsonResponse({"error": "Invalid settings"}, status=400)

    run = rag.answer(question, mode, size, k, batch="interactive")
    return JsonResponse({
        "run_id": run.id, "mode": run.mode, "answer": run.answer, "error": run.error,
        "sources": run.retrieved, "retrieval_ms": run.retrieval_ms, "generation_ms": run.generation_ms,
        "total_ms": run.total_ms, "prompt_tokens": run.prompt_tokens,
    })


@login_required
def documents(request):
    if request.method == "POST":
        files = request.FILES.getlist("files")
        if not files:
            messages.error(request, "Choose at least one file.")
        for f in files:
            if Path(f.name).suffix.lower() not in (".pdf", ".txt", ".md"):
                messages.error(request, f"{f.name}: only PDF, TXT and MD are supported.")
                continue
            doc = Document.objects.create(title=Path(f.name).stem, file=f, uploaded_by=request.user)
            try:
                counts = ingest_document(doc)
                messages.success(request, f"{f.name}: " + ", ".join(f"{s}t→{n} chunks" for s, n in counts.items()))
            except Exception as e:
                doc.delete()
                messages.error(request, f"{f.name} failed: {e}")
        return redirect("documents")

    per_size = {
        (r["document_id"], r["chunk_size"]): r["n"]
        for r in Chunk.objects.values("document_id", "chunk_size").annotate(n=Count("id"))
    }
    docs = [
        {"doc": d, "counts": [(s, per_size.get((d.id, s), 0)) for s in settings.CHUNK_SIZES]}
        for d in Document.objects.order_by("-id")
    ]
    return render(request, "kb/documents.html", {"docs": docs, "sizes": settings.CHUNK_SIZES})
