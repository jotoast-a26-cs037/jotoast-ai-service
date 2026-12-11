"""Konsep editing default. Dipakai bila Gemini gagal, kuota habis, atau JSON tidak valid.

Sengaja sederhana: klip dipotong berurutan dari awal, bergantian antar klip, tiap potongan
sekitar 3 detik, sampai total mencapai MIN_TOTAL_SECONDS (atau footage habis).
Dulu tiap klip hanya diambil satu potongan, sehingga 2 klip hanya jadi sekitar 12 detik.
"""
import os

from app import config
from app.schemas import AnalyzeRequest, Clip, EditingConcept, Music

SEGMENT_SECONDS = 3.0
MIN_SEGMENT_SECONDS = 1.5


def build_fallback_concept(req: AnalyzeRequest) -> EditingConcept:
    target = min(float(os.getenv("MIN_TOTAL_SECONDS", "18")), config.MAX_TOTAL_SECONDS)
    cursor = [0.0] * len(req.clips)
    clips: list[Clip] = []
    total = 0.0
    prev_idx = -1

    while total < target - 0.05:
        added = False
        for i, info in enumerate(req.clips):
            if total >= target - 0.05:
                break
            if info.duration_seconds:
                length = min(SEGMENT_SECONDS, info.duration_seconds - cursor[i])
                if length < MIN_SEGMENT_SECONDS:
                    continue  # footage klip ini habis
            else:
                # Durasi tidak diketahui: hanya satu potongan per klip.
                if cursor[i] > 0:
                    continue
                length = config.DEFAULT_CLIP_SECONDS
            length = min(length, config.MAX_TOTAL_SECONDS - total)
            if length < 0.5:
                break
            clips.append(
                Clip(
                    clip_id=info.clip_id,
                    source_key=info.file_key,
                    start_seconds=round(cursor[i], 2),
                    end_seconds=round(cursor[i] + length, 2),
                    overlay_text=req.product.product_name if not clips else "",
                    transition="cut" if (not clips or i == prev_idx) else "slide",
                )
            )
            cursor[i] += length
            total += length
            prev_idx = i
            added = True
        if not added:
            break

    return EditingConcept(clips=clips, music=Music(), total_duration_seconds=round(total, 2))
