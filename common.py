"""Shared parts: database connection, local embedding model and anonymization."""

import os
import re

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()

# Viacjazyčný model (vrátane slovenčiny), beží lokálne -> dokumenty neodchádzajú do cloudu
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # 384 rozmerov
_embedder = None


def embedder():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding
        _embedder = TextEmbedding(EMBED_MODEL)  # pri prvom spustení stiahne model (~220 MB)
    return _embedder


def embed(texts: list[str]):
    return list(embedder().embed(texts))


def connect(register: bool = True):
    conn = psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5433"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
        dbname=os.getenv("POSTGRES_DB"),
        autocommit=True,
    )
    if register:
        register_vector(conn)
    return conn


# --- Anonymizácia pred odoslaním textu do LLM (GDPR) ---
# IBAN goes before the phone number, because digits inside an IBAN can look like one.
PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+"), "[E-MAIL]"),
    (re.compile(r"\bSK\d{2}(\s?\d{4}){5}\b", re.I), "[IBAN]"),
    (re.compile(r"(?:\+|\b00|\b)421(?:[\s/-]?\d){9}\b|\b0\d{3}[\s/-]?\d{3}[\s/-]?\d{3}\b"), "[TELEFÓN]"),
    # with a slash, or 9-10 digits whose 3rd digit can start a month (women have month + 50)
    (re.compile(r"\b\d{6}\s?/\s?\d{3,4}\b|\b\d{2}[0156]\d[0-3]\d{4,5}\b"), "[RODNÉ ČÍSLO]"),
]


def anonymize(text: str) -> tuple[str, int]:
    """Nahradí osobné údaje zástupnými značkami. Vráti text a počet náhrad."""
    total = 0
    for pattern, label in PATTERNS:
        text, n = pattern.subn(label, text)
        total += n
    return text, total
