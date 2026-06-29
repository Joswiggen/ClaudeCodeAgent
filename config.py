"""Konfiguracja i stałe globalne CodeAgent."""
import builtins as _bi

EXTENSIONS = [".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".bat", ".sh"]
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 6
COLLECTION_NAME = "codebase"
IGNORE_DIRS = ["__pycache__", ".git", "chroma_db", "node_modules", ".venv", "venv"]

# Wbudowane funkcje Pythona — nie traktujemy ich jako węzłów-funkcji aplikacji.
_PY_BUILTINS = set(dir(_bi))
