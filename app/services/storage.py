"""Mengambil klip dari Supabase Storage (bucket publik) ke folder SAMPLES_DIR.

Aktif hanya bila SUPABASE_URL terisi. Bucket publik, jadi tidak perlu secret key.
"""
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from app import config  # noqa: F401  (memastikan .env sudah dimuat)

_WIB = timezone(timedelta(hours=7))


def _base_url() -> str:
    return os.getenv("SUPABASE_URL", "").rstrip("/")


def _bucket() -> str:
    return os.getenv("SUPABASE_BUCKET", "jotoast-videos")


def enabled() -> bool:
    return bool(_base_url())


def upload_object_path(file_key: str) -> str:
    """uploads/2026/12/05/<file_key>. Sama dengan aturan di API dan render worker."""
    head = file_key.split("_")[0]
    ts = int(head) if head.isdigit() else 0
    when = datetime.fromtimestamp(ts / 1000, tz=_WIB) if ts > 10**12 else datetime.now(_WIB)
    return f"uploads/{when:%Y/%m/%d}/{file_key}"


def _public_url(object_path: str) -> str:
    return f"{_base_url()}/storage/v1/object/public/{_bucket()}/{object_path}"


def fetch_clip(file_key: str, dest: Path) -> bool:
    """Unduh klip ke dest. True bila berhasil. Mencoba lokasi baru, lalu lokasi lama."""
    if not enabled():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    for obj in (upload_object_path(file_key), f"uploads/{file_key}"):
        tmp = dest.with_name(dest.name + ".part")
        try:
            with httpx.stream("GET", _public_url(obj), timeout=120, follow_redirects=True) as r:
                if r.status_code != 200:
                    continue
                with open(tmp, "wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
            tmp.replace(dest)
            return True
        except httpx.HTTPError as err:
            print(f"[storage] gagal unduh {obj}: {err}")
        finally:
            tmp.unlink(missing_ok=True)
    return False