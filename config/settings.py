import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _ints(name: str, default: str) -> list[int]:
    return [int(x) for x in os.getenv(name, default).split(",") if x.strip()]


SECRET_KEY = os.getenv("SECRET_KEY", "dev-only-change-me")
DEBUG = os.getenv("DEBUG", "1") == "1"
ALLOWED_HOSTS = os.getenv("ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "kb",
]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
ROOT_URLCONF = "config.urls"
TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "DIRS": [],
    "APP_DIRS": True,
    "OPTIONS": {"context_processors": [
        "django.template.context_processors.request",
        "django.contrib.auth.context_processors.auth",
        "django.contrib.messages.context_processors.messages",
    ]},
}]
WSGI_APPLICATION = "config.wsgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.getenv("DB_NAME", "rag_research"),
        "USER": os.getenv("DB_USER", "postgres"),
        "PASSWORD": os.getenv("DB_PASSWORD", ""),
        "HOST": os.getenv("DB_HOST", "localhost"),
        "PORT": os.getenv("DB_PORT", "5432"),
    }
}

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_TZ = True
STATIC_URL = "static/"
MEDIA_URL = "media/"
MEDIA_ROOT = BASE_DIR / "media"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
LOGIN_URL = "/admin/login/"
DATA_UPLOAD_MAX_MEMORY_SIZE = 50 * 1024 * 1024

# ---- RAG / experiment settings ----
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

EMBED_BACKEND = os.getenv("EMBED_BACKEND", "local")  # "local" (sentence-transformers) or "infinity"
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cpu")      # cpu or cuda
INFINITY_BASE_URL = os.getenv("INFINITY_BASE_URL", "").rstrip("/")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))
EMBED_QUERY_PREFIX = os.getenv("EMBED_QUERY_PREFIX", "")

# Chunk sizes are counted with the embedding model's own tokenizer unless you override it
TOKENIZER_NAME = os.getenv("TOKENIZER_NAME") or EMBEDDING_MODEL
ALLOW_TOKENIZER_FALLBACK = os.getenv("ALLOW_TOKENIZER_FALLBACK", "0") == "1"

CHUNK_SIZES = _ints("CHUNK_SIZES", "250,500,750,1000")
TOP_K_VALUES = _ints("TOP_K_VALUES", "1,3,5,10")
DEFAULT_CHUNK_SIZE = int(os.getenv("DEFAULT_CHUNK_SIZE", "500"))
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))
OVERLAP_RATIO = float(os.getenv("OVERLAP_RATIO", "0.1"))

TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
SEED = int(os.getenv("SEED", "42"))
SEND_SEED = os.getenv("SEND_SEED", "0") == "1"                 # not every API honours "seed"
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "")   # Gemini: minimal/low/medium/high; empty = model default
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "5"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "512"))
