import os

from dotenv import load_dotenv

load_dotenv()

PORT = int(os.getenv("PORT", "8000"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "")
DEFAULT_CLIP_SECONDS = float(os.getenv("DEFAULT_CLIP_SECONDS", "5"))
