from django.conf import settings
from django.db import models
from pgvector.django import VectorField


class Document(models.Model):
    title = models.CharField(max_length=255)
    file = models.FileField(upload_to="docs/")
    n_chars = models.PositiveIntegerField(default=0)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    uploaded_by = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL)

    def __str__(self):
        return self.title


class Chunk(models.Model):
    """One row per (document, chunk size, position) so every chunk size lives side by side."""
    document = models.ForeignKey(Document, related_name="chunks", on_delete=models.CASCADE)
    chunk_size = models.PositiveIntegerField(db_index=True)
    overlap = models.PositiveIntegerField()
    position = models.PositiveIntegerField()
    text = models.TextField()
    token_count = models.PositiveIntegerField()
    embedding = VectorField(dimensions=settings.EMBED_DIM)

    class Meta:
        unique_together = [("document", "chunk_size", "position")]
        ordering = ["document_id", "chunk_size", "position"]

    def __str__(self):
        return f"{self.document_id}/{self.chunk_size}/{self.position}"


class Question(models.Model):
    text = models.TextField()
    reference_answer = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.text[:80]


class ExperimentRun(models.Model):
    MODES = [("rag", "RAG"), ("llm", "LLM only")]

    batch = models.CharField(max_length=100, blank=True, db_index=True)
    created_at = models.DateTimeField(auto_now_add=True)
    question = models.ForeignKey(Question, null=True, blank=True, on_delete=models.SET_NULL)
    question_text = models.TextField()
    mode = models.CharField(max_length=3, choices=MODES)
    chunk_size = models.PositiveIntegerField(null=True, blank=True)
    top_k = models.PositiveIntegerField(null=True, blank=True)
    repetition = models.PositiveIntegerField(default=1)
    llm_model = models.CharField(max_length=100, blank=True)
    embedding_model = models.CharField(max_length=200, blank=True)

    answer = models.TextField(blank=True)
    error = models.TextField(blank=True)
    retrieved = models.JSONField(default=list, blank=True)  # [{chunk_id, document, position, score, text}]
    prompt_tokens = models.PositiveIntegerField(null=True, blank=True)
    completion_tokens = models.PositiveIntegerField(null=True, blank=True)
    retrieval_ms = models.FloatField(null=True, blank=True)
    generation_ms = models.FloatField(null=True, blank=True)
    total_ms = models.FloatField(null=True, blank=True)

    # automated (LLM-judge) scores, 1-5 scale; precision is 0-1
    context_relevance = models.FloatField(null=True, blank=True)
    faithfulness = models.FloatField(null=True, blank=True)
    answer_relevance = models.FloatField(null=True, blank=True)
    correctness_auto = models.FloatField(null=True, blank=True)
    precision_auto = models.FloatField(null=True, blank=True)

    # human assessment (fill in via admin)
    correctness_human = models.FloatField(null=True, blank=True)
    faithfulness_human = models.FloatField(null=True, blank=True)
    chunk_labels = models.JSONField(default=list, blank=True, help_text="Human relevance labels per retrieved chunk, e.g. [1,0,1]")
    precision_human = models.FloatField(null=True, blank=True)
    notes = models.TextField(blank=True)

    class Meta:
        ordering = ["-id"]

    def __str__(self):
        return f"#{self.id} {self.mode} size={self.chunk_size} k={self.top_k}"
