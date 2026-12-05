"""Analisis video dengan Gemini dan penyusunan konsep editing.

Alur: kirim klip + prompt v1 -> minta JSON -> validasi -> EditingConcept.
Jika langkah mana pun gagal (key kosong, kuota habis, JSON rusak, dll)
-> pakai build_fallback_concept.
"""
import time
import os
import time
import base64
import hashlib
import json
import logging
import re
from pathlib import Path

from app import config
from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    Clip,
    EditingConcept,
    Music,
)
from app.services.classifier import classify_text
from app.services.fallback import build_fallback_concept

log = logging.getLogger("analyzer")

PROMPT_VERSION = "v3"
TRANSITIONS = {"fade", "cut", "slide"}
MIME_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/mov",
    ".webm": "video/webm",
    ".avi": "video/avi",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpg",
    ".3gp": "video/3gpp",
}
MIN_CLIP_SECONDS = 1.0

JOTOAST_KONTEKS = """Tentang Jo Toast:
- UMKM F&B dekat kampus (Jl. Raya Telang), pelanggan utama mahasiswa. Slogan: "Rasanya JO TOAST Banget di Mulut". Instagram @Jotoast.
- Menu:
  * Toast roti tawar (Rp6.000-12.000): Sausage and Cheese, Beef and Cheese, Cheese and Milk, Original, dan varian Crunchy (Milky, Tiramisu, Chocolate, Matcha).
  * Toast coklat dan toast pandan (Rp6.000-9.000): varian Crunchy yang sama, Cheese and Milk, Original.
  * Topping keju (Rp2.000).
  * Coffee (Rp10.000-12.000): Caramel, Pandan, Hazelnut, Butterscotch, Milk.
  * Rice bowl (Rp10.000-17.000): Chicken Pop, Chicken Pop with Egg, Beef Slice with Egg, Rice Bowl Mix, dengan saus Lada Hitam atau Sambal Korek.
- Footage asli berisi persiapan memasak, penyajian, dan hasil akhir. Urutan terbaik biasanya: proses (dipanggang, dilelehkan, dituang) -> penyajian -> close-up hasil akhir yang menggugah selera."""


# ---------- prompt ----------
def _build_prompt(req: AnalyzeRequest) -> str:
    p = req.product
    ids = ", ".join(f'"{c.clip_id}"' for c in req.clips)
    extra = f"\nInstruksi tambahan dari pemilik: {req.instruction}" if req.instruction else ""
    return f"""Kamu editor video promosi untuk Jo Toast, UMKM kuliner dekat kampus.
Tugasmu: menyusun konsep editing video pendek vertikal 9:16 dari klip asli Jo Toast yang diberikan.

{JOTOAST_KONTEKS}

Data promosi kali ini:
- Produk/menu: {p.product_name}
- Deskripsi: {p.description}
- Tujuan promosi: {p.promo_goal}
- Jenis konten: {p.content_type}
- Platform: {p.platform}
- Gaya video: {p.video_style}{extra}

Aturan:
1. Pilih bagian terbaik dari tiap klip: yang paling menggugah selera dan relevan dengan produk di atas.
2. Hanya pakai clipId berikut: {ids}.
3. startSeconds dan endSeconds dalam detik, sesuai durasi klip yang sebenarnya. Tiap potongan minimal 1 detik.
4. Total durasi semua potongan maksimal {config.MAX_TOTAL_SECONDS:g} detik.
5. overlayText: teks pendek (maksimal 6 kata), boleh kosong. Boleh menyebut nama menu atau harga, tetapi hanya yang ada di daftar menu atau deskripsi.
6. transition salah satu dari: "fade", "cut", "slide".
7. script: naskah voice-over bahasa Indonesia yang santai dan akrab untuk mahasiswa, sesuai gaya video dan panjang total video. Hanya sebut hal yang terlihat di video atau tertulis di deskripsi. Jangan mengarang bahan, harga, promo, atau klaim lain.
8. caption: caption {p.platform} dalam bahasa Indonesia, boleh memakai slogan Jo Toast, diakhiri 3-5 hashtag (contoh: #jotoast plus hashtag yang cocok dengan menu).
9. Jangan menyebut nama kampus, tempat, atau merek yang tidak ada di data di atas.

Balas HANYA dengan JSON valid tanpa teks lain, dengan bentuk persis:
{{
  "clips": [
    {{"clipId": "...", "startSeconds": 0, "endSeconds": 5, "overlayText": "...", "transition": "fade"}}
  ],
  "script": "...",
  "caption": "..."
}}"""

# ---------- video ----------
def _resolve(file_key: str) -> Path:
    # .name mencegah file_key keluar dari folder samples
    name = Path(file_key).name
    path = Path(config.SAMPLES_DIR) / name
    if not path.is_file():
        # Klip belum ada di folder lokal: ambil dari Supabase Storage (bila aktif)
        from app.services import storage

        storage.fetch_clip(name, path)
    if not path.is_file():
        raise FileNotFoundError(f"Video tidak ditemukan: {path}")
    return path


def _load_clips(req: AnalyzeRequest) -> list[tuple[str, Path]]:
    items = [(c.clip_id, _resolve(c.file_key)) for c in req.clips]
    total_mb = sum(p.stat().st_size for _, p in items) / (1024 * 1024)
    if total_mb > config.MAX_VIDEO_MB:
        raise ValueError(
            f"Total video {total_mb:.1f} MB melebihi batas {config.MAX_VIDEO_MB:g} MB"
        )
    return items


# ---------- cache ----------
def _cache_path(prompt: str, items: list[tuple[str, Path]]) -> Path:
    h = hashlib.sha256()
    h.update(f"{config.GEMINI_MODEL}|{PROMPT_VERSION}|{prompt}".encode())
    for clip_id, path in items:
        st = path.stat()
        h.update(f"|{clip_id}|{path.name}|{st.st_size}|{st.st_mtime_ns}".encode())
    return Path(".cache") / "gemini" / f"{h.hexdigest()}.txt"

def _save_cache(prompt: str, items: list[tuple[str, Path]], text: str) -> None:
    if not config.GEMINI_CACHE:
        return
    cache = _cache_path(prompt, items)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(text, encoding="utf-8")

RETRYABLE = ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "high demand")


def _model_chain() -> list[str]:
    extra = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
    return [config.GEMINI_MODEL] + [m for m in extra if m != config.GEMINI_MODEL]


def _call_with_retry(client, parts: list[dict]) -> str:
    last_exc: Exception | None = None
    for model in _model_chain():
        for attempt in range(3):
            try:
                interaction = client.interactions.create(model=model, input=parts)
                return interaction.output_text
            except Exception as exc:
                last_exc = exc
                if not any(k in str(exc) for k in RETRYABLE):
                    raise  # error lain (key salah, 404, dll) tidak perlu diulang
                wait = 5 * (2**attempt)  # 5, 10, 20 detik
                log.warning("%s sibuk (percobaan %d/3), tunggu %ds", model, attempt + 1, wait)
                time.sleep(wait)
        log.warning("Pindah dari model %s", model)
    raise last_exc  # type: ignore[misc]

def _upload_and_wait(client, path: Path, mime: str):
    """Unggah ke File API Gemini lalu tunggu sampai ACTIVE."""
    f = client.files.upload(file=str(path), config={"mime_type": mime})
    deadline = time.time() + 180
    while not f.state or f.state.name != "ACTIVE":
        if f.state and f.state.name == "FAILED":
            raise RuntimeError(f"Gemini gagal memproses video {path.name}")
        if time.time() > deadline:
            raise TimeoutError(f"Pemrosesan video {path.name} terlalu lama")
        time.sleep(3)
        f = client.files.get(name=f.name)
    return f

# ---------- Gemini ----------
def _ask_gemini(prompt: str, items: list[tuple[str, Path]]) -> str:
    cache = _cache_path(prompt, items)
    if config.GEMINI_CACHE and cache.is_file():
        log.info("Pakai jawaban dari cache: %s", cache.name)
        return cache.read_text(encoding="utf-8")

    from google import genai  # impor di sini supaya tes tanpa Gemini tetap ringan

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    total_mb = sum(p.stat().st_size for _, p in items) / (1024 * 1024)
    use_files = total_mb > config.MAX_INLINE_MB
    if use_files:
        log.info("Total video %.1f MB: pakai File API", total_mb)

    parts: list[dict] = []
    for clip_id, path in items:
        mime = MIME_TYPES.get(path.suffix.lower(), "video/mp4")
        parts.append({"type": "text", "text": f'Klip dengan clipId "{clip_id}":'})
        if use_files:
            f = _upload_and_wait(client, path, mime)
            parts.append({"type": "video", "uri": f.uri, "mime_type": mime})
        else:
            parts.append(
                {
                    "type": "video",
                    "data": base64.b64encode(path.read_bytes()).decode("utf-8"),
                    "mime_type": mime,
                }
            )
    parts.append({"type": "text", "text": prompt})  # teks setelah video

    text = _call_with_retry(client, parts)
    if not text:
        raise ValueError("Gemini tidak mengembalikan teks")
    return text


# ---------- validasi ----------
def _parse_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Jawaban Gemini bukan JSON")
    body = text[start : end + 1]
    body = re.sub(r",\s*([}\]])", r"\1", body)  # buang koma sisa sebelum } atau ]
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError("JSON bukan objek")
    return data


def _to_concept(data: dict, req: AnalyzeRequest) -> EditingConcept:
    known = {c.clip_id: c for c in req.clips}
    clips: list[Clip] = []
    total = 0.0

    for raw in data.get("clips", []):
        info = known.get(raw.get("clipId"))
        if info is None:
            continue  # clipId karangan Gemini, abaikan
        start = max(0.0, float(raw.get("startSeconds", 0)))
        end = float(raw.get("endSeconds", 0))
        if info.duration_seconds:
            end = min(end, info.duration_seconds)
        room = config.MAX_TOTAL_SECONDS - total
        end = min(end, start + room)
        if end - start < MIN_CLIP_SECONDS:
            continue
        transition = raw.get("transition")
        clips.append(
            Clip(
                clip_id=info.clip_id,
                source_key=info.file_key,  # dari request, bukan dari Gemini
                start_seconds=round(start, 2),
                end_seconds=round(end, 2),
                overlay_text=str(raw.get("overlayText") or "")[:60],
                transition=transition if transition in TRANSITIONS else "fade",
            )
        )
        total += end - start

    if not clips:
        raise ValueError("Tidak ada potongan klip yang valid")
    return EditingConcept(
        clips=clips, music=Music(), total_duration_seconds=round(total, 2)
    )


def _text_field(data: dict, key: str) -> str:
    value = str(data.get(key) or "").strip()
    if not value:
        raise ValueError(f"Field '{key}' kosong")
    return value


# ---------- titik masuk ----------
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    product = req.product
    category = classify_text(f"{product.product_name} {product.description}").label

    try:
        if not config.GEMINI_API_KEY or not config.GEMINI_MODEL:
            raise RuntimeError("GEMINI_API_KEY / GEMINI_MODEL belum diisi")
        items = _load_clips(req)
        prompt = _build_prompt(req)
        raw = _ask_gemini(prompt, items)
        data = _parse_json(raw)
        _save_cache(prompt, items, raw)
        return AnalyzeResponse(
            category=category,
            editing_concept=_to_concept(data, req),
            script=_text_field(data, "script"),
            caption=_text_field(data, "caption"),
            used_fallback=False,
        )
    except Exception as exc:  # semua kegagalan -> jalur cadangan
        log.warning("Gemini gagal, pakai konsep default: %s: %s", type(exc).__name__, exc)
        return AnalyzeResponse(
            category=category,
            editing_concept=build_fallback_concept(req),
            script=f"Contoh naskah untuk {product.product_name}.",
            caption=f"Contoh caption untuk {product.product_name} #jotoast",
            used_fallback=True,
        )