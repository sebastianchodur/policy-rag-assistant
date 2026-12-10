"""Anonymization, prompt, citations and keyword ranking (no database, no LLM calls)."""

import pytest

from common import anonymize
from keywords import bm25, fuse, stems
from rag import build_prompt, citations

HIT = {"doc_id": "SM-03", "doc_title": "Reklamácie", "section": "§4 Kontaktné osoby",
       "content": "Jana Modelová, jana@firma.example, telefón +421 900 123 456."}


@pytest.mark.parametrize("text, label", [
    ("jana.modelova@modelova-vyroba.example", "[E-MAIL]"),
    ("+421 900 123 456", "[TELEFÓN]"),
    ("00421900123456", "[TELEFÓN]"),
    ("0900 123 456", "[TELEFÓN]"),
    ("0900/123-456", "[TELEFÓN]"),
    ("SK45 8428 6977 3664 7065 6820", "[IBAN]"),
    ("SK4584286977366470656820", "[IBAN]"),
    ("900101/1234", "[RODNÉ ČÍSLO]"),
    ("9051011234", "[RODNÉ ČÍSLO]"),
])
def test_personal_data_is_replaced(text, label):
    assert anonymize(f"Údaj: {text}, koniec") == (f"Údaj: {label}, koniec", 1)


@pytest.mark.parametrize("text", ["Nákup nad 5 000 € bez DPH", "SM-04 §2", "od 6:00 do 14:00", "každých 2 000 motohodín",
                                  "faktúra 202600001"])
def test_ordinary_numbers_stay(text):
    assert anonymize(text) == (text, 0)


def test_question_and_sources_are_anonymized_before_sending():
    prompt, removed = build_prompt("Môj kolega 900101/1234 (0911 222 333) chce reklamovať.", [HIT])
    for secret in ("900101", "0911", "jana@", "900 123"):
        assert secret not in prompt
    assert removed == 4


def test_citations():
    assert citations("Áno [SM-04 §2]. Aj [SM-04 §3, §5] a [SM-10 §2].") == {
        ("SM-04", "§2"), ("SM-04", "§3"), ("SM-04", "§5"), ("SM-10", "§2")}
    assert citations("V smerniciach som odpoveď nenašiel.") == set()


def test_keywords_ignore_endings_and_accents():
    assert stems("zmluvu") == stems("Zmluvy")
    scores = bm25("Môžem vložiť zmluvu?", ["Dovolenka sa podáva vopred.", "Zakázané je vkladať zmluvy."])
    assert scores[1] > scores[0] == 0


def test_fusion_prefers_items_in_both_rankings():
    assert fuse([1, 2, 3], [4, 2])[0] == 2
