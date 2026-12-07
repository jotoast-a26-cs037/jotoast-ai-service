"""Analisis video dengan Gemini dan penyusunan konsep editing.

Alur: kirim klip + prompt -> minta JSON -> validasi -> EditingConcept.
Jika langkah mana pun gagal (key kosong, kuota habis, JSON rusak, dll)
-> pakai build_fallback_concept.
"""
import base64
import hashlib
import json
import logging
import os
import re
import time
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

PROMPT_VERSION = "v10"
TRANSITIONS = {"cut", "fade", "slide", "flash"}
EFFECTS = {"zoom_in", "zoom_out", "punch", "pan", "shake", "none"}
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
# Potongan yang lebih panjang dari ini dipangkas, supaya ritme video tetap cepat
# walaupun Gemini mengusulkan potongan panjang.
MAX_SEGMENT_SECONDS = float(os.getenv("MAX_SEGMENT_SECONDS", "5"))

# Penjaga: ganti kata Inggris yang lolos dari Gemini pada teks overlay.
_EN_ID = [
    (r"super (\w+)", r"\1 Banget"),
    (r"fresh from the pan", "Baru Digoreng"),
    (r"golden crispy", "Renyah Banget"),
    (r"must try", "Wajib Coba"),
    (r"try it", "Coba Yuk"),
    (r"crispy", "Renyah"),
    (r"crunchy", "Renyah"),
    (r"golden", "Keemasan"),
    (r"fresh", "Segar"),
    (r"cheesy", "Kejunya Melar"),
    (r"yummy", "Enak"),
    (r"delicious", "Lezat"),
    (r"hot", "Panas"),
]


def _indo_overlay(text: str) -> str:
    for pat, rep in _EN_ID:
        text = re.sub(r"\b" + pat + r"\b", rep, text, flags=re.IGNORECASE)
    return text


JOTOAST_KONTEKS = """Tentang Jo Toast:
- UMKM F&B dekat kampus (Jl. Raya Telang), pelanggan utama mahasiswa. Slogan: "Rasanya JO TOAST Banget di Mulut". Instagram @Jotoast.
- Menu:
  * Toast roti tawar (Rp6.000-12.000): Sausage and Cheese, Beef and Cheese, Cheese and Milk, Original, dan varian Crunchy (Milky, Tiramisu, Chocolate, Matcha).
  * Toast coklat dan toast pandan (Rp6.000-9.000): varian Crunchy yang sama, Cheese and Milk, Original.
  * Topping keju (Rp2.000).
  * Coffee (Rp10.000-12.000): Caramel, Pandan, Hazelnut, Butterscotch, Milk.
  * Rice bowl (Rp10.000-17.000): Chicken Pop, Chicken Pop with Egg, Beef Slice with Egg, Rice Bowl Mix, dengan saus Lada Hitam atau Sambal Korek.
- Footage asli berisi persiapan memasak, penyajian, dan hasil akhir."""


# ---------- prompt ----------
def _durations_text(req: AnalyzeRequest) -> str:
    known = [f'"{c.clip_id}" = {c.duration_seconds:g} detik' for c in req.clips if c.duration_seconds]
    return ("Durasi klip: " + "; ".join(known) + ".") if known else ""


def _build_prompt(req: AnalyzeRequest) -> str:
    p = req.product
    ids = ", ".join(f'"{c.clip_id}"' for c in req.clips)
    extra = f"\nInstruksi tambahan dari pemilik: {req.instruction}" if req.instruction else ""
    max_total = config.MAX_TOTAL_SECONDS
    if p.price:
        price_rule = (
            f'Harga yang boleh disebut hanya "{p.price}" (dari pemilik), dan hanya di script atau caption. '
            "Jangan menaruh harga di overlayText, karena lencana harga ditambahkan otomatis oleh sistem."
        )
    else:
        price_rule = "Pemilik tidak memberi harga: jangan menyebut harga atau promo apa pun di overlayText, script, maupun caption."
    return f"""Kamu editor video promosi untuk Jo Toast, UMKM kuliner dekat kampus.
Tugasmu: menyusun konsep editing video pendek vertikal 9:16 (Reels/TikTok) dari klip asli Jo Toast yang diberikan. Video harus cepat, hidup, dan bikin lapar dalam 2 detik pertama.

{JOTOAST_KONTEKS}

Data promosi kali ini:
- Produk/menu: {p.product_name}
- Deskripsi: {p.description}
- Tujuan promosi: {p.promo_goal}
- Jenis konten: {p.content_type}
- Platform: {p.platform}
- Gaya video: {p.video_style}{extra}

{_durations_text(req)}

Aturan:
1. Pilih bagian terbaik dari tiap klip: yang paling menggugah selera dan relevan dengan produk di atas. HINDARI bagian yang buram, goyang, gelap, tertutup tangan atau plastik, atau hanya menampilkan sendok mengaduk tanpa makanan yang jelas. Utamakan close-up makanan yang jelas dan menggoda: renyah, saus dituang, uap panas, keju melar, hasil akhir yang rapi. JANGAN memakai potongan yang hanya menampilkan nasi polos atau selada, dan maksimal satu potongan berisi adegan mengaduk. Pilih potongan dengan ayam krispi dan saus yang terlihat jelas, dan hindari potongan saat tangan atau plastik menutupi lensa.
2. Hanya pakai clipId berikut: {ids}.
3. startSeconds dan endSeconds dalam detik, sesuai durasi klip yang sebenarnya. Satu klip BOLEH dipotong beberapa kali (bagian yang berbeda, tidak saling tumpang tindih), dan potongan dari klip berbeda boleh berselang-seling.
4. RITME CEPAT DAN BERVARIASI, jangan semua potongan sama panjang: potongan pertama (hook) 1,5 sampai 2 detik, potongan tengah 2 sampai 3 detik, lalu semakin cepat menjelang akhir (1,5 sampai 2 detik), dan potongan terakhir (ajakan) 2 sampai 3 detik. Minimal 1,5 detik, jangan lebih dari {MAX_SEGMENT_SECONDS:g} detik. WAJIB variasi: dilarang memakai durasi yang sama pada dua potongan berturut-turut, dan selisih durasi antar potongan yang bersebelahan minimal 0,4 detik. Contoh pola durasi: 1,6; 2,6; 1,8; 2,8; 1,5; 2,2; 2,6. Jangan membulatkan semua durasi ke 2,5 detik. Potongan pertama (hook) harus close-up makanan paling menggoda, tanpa sendok atau tangan di dalam bingkai. Total durasi semua potongan antara {max(max_total - 8, 10):g} dan {max_total:g} detik, jadi biasanya {max(round(max_total / 3.5), 4)} sampai {max(round(max_total / 2.5), 6)} potongan.
5. HOOK: potongan PERTAMA harus momen paling menggugah di seluruh klip (keju melar atau meleleh, saus dituang, uap panas, suapan, close-up yang renyah), walaupun momen itu terjadi di bagian akhir klip. Potongan pertama wajib punya overlayText 2-5 kata yang bikin lapar atau penasaran, dan transition "cut".
6. ALUR: hook -> proses memasak -> penyajian -> close-up hasil akhir. Potongan TERAKHIR berisi ajakan pendek di overlayText (contoh: "Mampir Yuk!", singkat, maksimal 3 kata).
7. overlayText: maksimal 5 kata, boleh kosong untuk beberapa potongan, jangan mengulang teks yang sama, jangan berisi harga. Buat singkat, punchy, dan menggugah (2 sampai 4 kata), pakai kata seruan atau kata kerja, misalnya Gurih Parah!, Krispi Banget!, atau Sikat Sekarang!. Tanpa emoji.
8. effect (gerak kamera) salah satu dari: "zoom_in", "zoom_out", "punch", "pan", "shake", "none". Pakai "punch" untuk hook dan close-up, "zoom_in" untuk proses memasak, "pan" untuk adegan lebar, "zoom_out" untuk penyajian. "shake" maksimal satu kali. Potongan berurutan jangan memakai effect yang sama.
9. transition (cara potongan itu MASUK) salah satu dari: "cut", "slide", "flash", "fade". Potongan pertama selalu "cut". Pakai "slide" saat pindah adegan atau pindah klip, "flash" untuk momen penekanan (maksimal 2 kali), "fade" jarang saja, sisanya "cut".
10. script: naskah bahasa Indonesia yang santai, akrab, ceria, dan penuh semangat untuk mahasiswa, seperti teman yang heboh merekomendasikan makanan enak. Pakai kalimat pendek (maksimal 10 kata per kalimat), sesekali seruan, dan buka dengan satu pertanyaan atau pernyataan yang bikin penasaran. Sesuaikan dengan gaya video. PANJANG NASKAH HARUS PAS dengan video: hitung dulu total durasi semua potongan (T detik), lalu tulis script sekitar T x 2,5 kata (kira-kira 55 kata untuk 22 detik, 65 kata untuk 26 detik, 75 kata untuk 30 detik). Jangan kurang dari 2,2 dan jangan lebih dari 2,8 kata per detik. Kalimat pertama adalah hook yang selaras dengan potongan pertama. Hanya sebut hal yang terlihat di video atau tertulis di deskripsi. Jangan mengarang bahan, promo, atau klaim lain.
11. caption: caption {p.platform} dalam bahasa Indonesia, boleh memakai slogan Jo Toast, diakhiri 3-5 hashtag (contoh: #jotoast plus hashtag yang cocok dengan menu).
12. {price_rule}
13. Jangan menyebut nama kampus, tempat, atau merek yang tidak ada di data di atas.

ATURAN TAMBAHAN (v8):
- Pilih HANYA adegan makanan jadi yang tampak jelas, tajam, dan dekat (close-up). Hindari adegan mengaduk, menggoreng, tangan yang menutupi makanan, plastik, wadah kosong, atau gambar buram dan goyang.
- Jika sebuah bagian video terlihat buram atau goyang, jangan dipilih.
- Semua overlayText WAJIB berbahasa Indonesia santai dan singkat. Dilarang memakai bahasa Inggris, termasuk satu kata saja. Contoh yang DILARANG: Golden, Crispy, Crunchy, Fresh, Hot, Cheesy, Yummy, Delicious, Try it, Must try. Gunakan padanannya: Renyah, Segar, Panas, Kejunya Melar, Enak, Lezat, Coba Yuk, Wajib Coba.
- ADEGAN BERBEDA: setiap potongan WAJIB dari adegan dan posisi kamera yang berbeda. Dilarang mengambil dua potongan dari adegan yang sama walaupun waktunya berbeda. Kalau bahan video terbatas, lebih baik potongannya sedikit (minimal 3) daripada mengulang adegan.
- Maksimal SATU potongan yang menampilkan jepitan, tangan, atau saringan penggorengan. Utamakan close-up makanan jadi yang tajam dan stabil, lalu proses yang jelas dan tidak goyang.
- Variasikan sticker antar klip, jangan semuanya sama.

Balas HANYA dengan JSON valid tanpa teks lain, dengan bentuk persis (ini hanya contoh bentuk, isi sesuai videonya):
{{
  "clips": [
    {{"clipId": "...", "startSeconds": 6, "endSeconds": 9, "overlayText": "Kejunya Melar Banget!", "transition": "cut", "effect": "punch"}},
    {{"clipId": "...", "startSeconds": 0, "endSeconds": 3, "overlayText": "", "transition": "slide", "effect": "zoom_in"}}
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


def _format_price(price: str | None) -> str | None:
    """'8000' / '8.000' / 'Rp8000' -> 'Rp8.000'. Teks bebas dipakai apa adanya (maks. 24 huruf)."""
    s = str(price or "").strip()
    if not s:
        return None
    if re.fullmatch(r"(?i)(rp\.?\s*)?[\d.,]+", s):
        digits = re.sub(r"\D", "", s)
        if digits:
            return "Rp" + f"{int(digits):,}".replace(",", ".")
    return s[:24]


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
        end = min(end, start + MAX_SEGMENT_SECONDS)  # jaga ritme tetap cepat
        room = config.MAX_TOTAL_SECONDS - total
        end = min(end, start + room)
        if end - start < MIN_CLIP_SECONDS:
            continue
        transition = raw.get("transition")
        if not clips:
            transition = "cut"  # potongan pertama tidak punya potongan sebelumnya
        elif transition not in TRANSITIONS:
            transition = "cut"
        effect = raw.get("effect")
        clips.append(
            Clip(
                clip_id=info.clip_id,
                source_key=info.file_key,  # dari request, bukan dari Gemini
                start_seconds=round(start, 2),
                end_seconds=round(end, 2),
                overlay_text=_indo_overlay(str(raw.get("overlayText") or ""))[:60],
                transition=transition,
                effect=effect if effect in EFFECTS else None,
            )
        )
        total += end - start

    if not clips:
        raise ValueError("Tidak ada potongan klip yang valid")

    # Hook wajib ada. Kalau Gemini lupa, pakai nama menu.
    if not clips[0].overlay_text.strip():
        clips[0].overlay_text = req.product.product_name[:40]

    # Lencana harga hanya dari input pemilik, tidak pernah dari tebakan Gemini.
    badge = _format_price(req.product.price)
    if badge:
        clips[-1].badge = badge

    _warn_if_script_mismatch(data.get("script"), total)
    return EditingConcept(
        clips=clips, music=Music(), total_duration_seconds=round(total, 2)
    )


def _warn_if_script_mismatch(script, total: float) -> None:
    """Naskah ideal sekitar 2,2-2,8 kata per detik video. Di luar itu, narasi tidak akan pas."""
    words = len(str(script or "").split())
    if total <= 0 or not words:
        return
    wps = words / total
    msg = "Naskah %d kata untuk video %.1f detik (%.2f kata/detik, target 2,2-2,8)"
    if wps < 2.0 or wps > 3.0:
        log.warning(msg + ": tidak pas", words, total, wps)
    else:
        log.info(msg, words, total, wps)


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
