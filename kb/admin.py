from django.contrib import admin

from .models import Chunk, Document, ExperimentRun, Question


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ("id", "title", "n_chars", "uploaded_at", "uploaded_by")


@admin.register(Chunk)
class ChunkAdmin(admin.ModelAdmin):
    list_display = ("id", "document", "chunk_size", "position", "token_count")
    list_filter = ("chunk_size", "document")
    exclude = ("embedding",)
    list_per_page = 50


@admin.register(Question)
class QuestionAdmin(admin.ModelAdmin):
    list_display = ("id", "text", "created_at")


@admin.register(ExperimentRun)
class ExperimentRunAdmin(admin.ModelAdmin):
    list_display = ("id", "batch", "mode", "chunk_size", "top_k", "faithfulness", "answer_relevance",
                    "context_relevance", "correctness_human", "total_ms", "error")
    list_filter = ("batch", "mode", "chunk_size", "top_k")
    search_fields = ("question_text", "answer")
    readonly_fields = ("created_at", "retrieved", "prompt_tokens", "completion_tokens",
                       "retrieval_ms", "generation_ms", "total_ms")
