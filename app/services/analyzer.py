"""Analisis video dan penyusunan konsep editing.

KERANGKA: belum memanggil Gemini; selalu memakai konsep default (used_fallback=True).
TODO (Muh. Ali):
  1. Panggil Gemini dengan klip dan prompt v1.
  2. Validasi JSON hasilnya terhadap EditingConcept.
  3. Jika gagal / kuota habis / JSON tidak valid -> pakai build_fallback_concept.
"""
from app.schemas import AnalyzeRequest, AnalyzeResponse
from app.services.classifier import classify_text
from app.services.fallback import build_fallback_concept


def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    product = req.product
    category = classify_text(f"{product.product_name} {product.description}").label
    return AnalyzeResponse(
        category=category,
        editing_concept=build_fallback_concept(req),
        script=f"Contoh naskah untuk {product.product_name}.",
        caption=f"Contoh caption untuk {product.product_name} #jotoast",
        used_fallback=True,
    )
