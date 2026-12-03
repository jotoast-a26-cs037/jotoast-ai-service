import pytest

from app import config


@pytest.fixture(autouse=True)
def no_gemini(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")