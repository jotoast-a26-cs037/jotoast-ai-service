from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_classify():
    r = client.post("/classify", json={"text": "promo kopi susu"})
    assert r.status_code == 200
    assert set(r.json()) == {"label", "confidence"}


def test_analyze_video_fallback():
    body = {
        "contentId": "cnt_1",
        "product": {
            "productName": "Kopi Susu",
            "description": "Kopi susu gula aren",
            "promoGoal": "Menarik pembeli baru",
            "contentType": "promosi",
            "platform": "instagram",
            "videoStyle": "santai",
            "videoKeys": ["uploads/a.mp4"],
        },
        "clips": [{"clipId": "clip_1", "fileKey": "uploads/a.mp4", "durationSeconds": 12}],
    }
    r = client.post("/analyze-video", json=body)
    assert r.status_code == 200
    data = r.json()
    assert data["usedFallback"] is True
    assert data["editingConcept"]["clips"][0]["sourceKey"] == "uploads/a.mp4"
    total = data["editingConcept"]["totalDurationSeconds"]
    assert 0 < total <= 12


def test_analyze_video_requires_clips():
    r = client.post("/analyze-video", json={"contentId": "x", "product": {}, "clips": []})
    assert r.status_code == 422
