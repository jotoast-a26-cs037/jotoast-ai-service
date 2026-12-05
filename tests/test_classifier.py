from app.services.classifier import classify_text


def test_bentuk_hasil():
    res = classify_text("diskon akhir pekan untuk semua toast")
    assert isinstance(res.label, str) and res.label
    assert 0.0 <= res.confidence <= 1.0


def test_teks_kosong():
    res = classify_text("   ")
    assert res.label == "promosi_menu"
    assert res.confidence == 0.0
