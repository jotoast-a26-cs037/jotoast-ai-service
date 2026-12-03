"""Klasifikasi teks (~7 kelas, lihat jotoast-docs/label-schema.md).

KERANGKA: mengembalikan hasil tetap. TODO (Arya): ganti dengan model baseline
(misalnya TF-IDF + Logistic Regression) yang dilatih dari data tim DS.
"""
from app.schemas import ClassifyResponse


def classify_text(text: str) -> ClassifyResponse:
    return ClassifyResponse(label="promosi_menu", confidence=0.5)
