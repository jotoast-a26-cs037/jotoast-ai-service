"""Konsep editing default. Dipakai bila Gemini gagal, kuota habis, atau JSON tidak valid.

Sengaja sederhana: tiap klip dipotong dari awal dengan durasi tetap.
"""
from app import config
from app.schemas import AnalyzeRequest, Clip, EditingConcept, Music


def build_fallback_concept(req: AnalyzeRequest) -> EditingConcept:
    clips: list[Clip] = []
    total = 0.0
    for i, info in enumerate(req.clips):
        length = config.DEFAULT_CLIP_SECONDS
        if info.duration_seconds:
            length = min(length, info.duration_seconds)
        clips.append(
            Clip(
                clip_id=info.clip_id,
                source_key=info.file_key,
                start_seconds=0,
                end_seconds=length,
                overlay_text=req.product.product_name if i == 0 else "",
                transition="fade",
            )
        )
        total += length
    return EditingConcept(clips=clips, music=Music(), total_duration_seconds=total)
