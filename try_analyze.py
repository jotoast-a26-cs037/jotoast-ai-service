import logging

from app.schemas import AnalyzeRequest, ClipInfo, ContentInput
from app.services.analyzer import analyze

logging.basicConfig(level=logging.INFO)

req = AnalyzeRequest(
    content_id="uji-1",
    product=ContentInput(
        product_name="Rice Bowl Chicken Pop Lada Hitam",
        description="Nasi dengan chicken pop crispy dan saus lada hitam, porsi pas untuk makan siang mahasiswa.",
        promo_goal="menarik pembeli baru",
        content_type="video_promosi",
        platform="tiktok",
        video_style="santai",
        video_keys=["video-1.mp4", "video-2.mp4"],
    ),
    clips=[
        ClipInfo(clip_id="c1", file_key="video-1.mp4", duration_seconds=38.0),
        ClipInfo(clip_id="c2", file_key="video-2.mp4", duration_seconds=16.0),
    ],
)

res = analyze(req)
print(res.model_dump_json(by_alias=True, indent=2))