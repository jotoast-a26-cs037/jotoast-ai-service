"""Klasifikasi jenis konten. Model dilatih oleh scripts/train_classifier.py."""
import logging
from functools import lru_cache
from pathlib import Path

from app.schemas import ClassifyResponse

log = logging.getLogger("classifier")

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "classifier.joblib"
DEFAULT_LABEL = "promosi_menu"


@lru_cache(maxsize=1)
def _load_model():
    import joblib

    return joblib.load(MODEL_PATH)  # hanya muat berkas buatan sendiri


def classify_text(text: str) -> ClassifyResponse:
    """Teks -> (label, confidence). Gagal memuat model -> label cadangan, confidence 0."""
    if not text or not text.strip():
        return ClassifyResponse(label=DEFAULT_LABEL, confidence=0.0)
    try:
        model = _load_model()
        probs = model.predict_proba([text])[0]
        i = int(probs.argmax())
        return ClassifyResponse(label=str(model.classes_[i]), confidence=round(float(probs[i]), 4))
    except Exception as exc:
        log.warning("Model klasifikasi tidak bisa dipakai: %s: %s", type(exc).__name__, exc)
        return ClassifyResponse(label=DEFAULT_LABEL, confidence=0.0)
