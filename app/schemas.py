"""Model data. Harus sama dengan jotoast-docs/api/openapi.yaml.

JSON memakai camelCase (productName), kode Python memakai snake_case (product_name).
Jika kontrak berubah, ubah di sini dan di openapi.yaml sekaligus.
"""
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class ClassifyRequest(CamelModel):
    text: str = Field(min_length=1)


class ClassifyResponse(CamelModel):
    label: str  # sesuai jotoast-docs/label-schema.md
    confidence: float


class ContentInput(CamelModel):
    product_name: str
    description: str
    promo_goal: str
    content_type: str
    platform: str
    video_style: str
    video_keys: list[str]
    # Harga dari pemilik (opsional). Kalau diisi, jadi lencana harga di video.
    price: str | None = None


class ClipInfo(CamelModel):
    clip_id: str
    file_key: str
    duration_seconds: float | None = None


class AnalyzeRequest(CamelModel):
    content_id: str
    product: ContentInput
    clips: list[ClipInfo] = Field(min_length=1)
    instruction: str | None = None


class Clip(CamelModel):
    clip_id: str
    source_key: str
    start_seconds: float
    end_seconds: float
    overlay_text: str = ""
    # cut | fade | slide | flash
    transition: str = "fade"
    # zoom_in | zoom_out | punch | pan | shake | none. Kosong = render memilih sendiri.
    effect: str | None = None
    # Lencana kecil, misalnya harga "Rp8.000". Kosong = tidak ada lencana.
    badge: str | None = None
    # Stiker pendek di sisi layar, misalnya "ENAK!". Kosong = render memilih sendiri.
    sticker: str | None = None


class Music(CamelModel):
    track: str = "default"
    volume: float = 0.3


class EditingConcept(CamelModel):
    clips: list[Clip]
    music: Music = Music()
    total_duration_seconds: float


class AnalyzeResponse(CamelModel):
    category: str
    editing_concept: EditingConcept
    script: str
    caption: str
    used_fallback: bool
