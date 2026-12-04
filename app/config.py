import os

from dotenv import load_dotenv

load_dotenv()

PORT = int(os.getenv("PORT", "8000"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "")
DEFAULT_CLIP_SECONDS = float(os.getenv("DEFAULT_CLIP_SECONDS", "5"))

# Folder video sementara. Nanti diganti pengambilan dari storage.
SAMPLES_DIR = os.getenv("SAMPLES_DIR", "samples")
MAX_TOTAL_SECONDS = float(os.getenv("MAX_TOTAL_SECONDS", "30"))
# Batas total ukuran video yang dikirim langsung (MB)
MAX_INLINE_MB = float(os.getenv("MAX_INLINE_MB", "15"))
# Batas total ukuran video yang diterima sama sekali (MB). Di atas MAX_INLINE_MB dikirim via File API.
MAX_VIDEO_MB = float(os.getenv("MAX_VIDEO_MB", "150"))
# Simpan jawaban Gemini ke .cache supaya kuota tidak terbuang
GEMINI_CACHE = os.getenv("GEMINI_CACHE", "true").lower() == "true"