# jotoast-ai-service

Layanan FastAPI untuk klasifikasi, analisis video, dan pembuatan konsep editing Jotoast.
Layanan ini **internal**: hanya dipanggil `jotoast-api`, tidak oleh frontend.
Kontrak: `jotoast-docs/api/openapi.yaml` (bagian Layanan AI).

## Status

Kerangka. Endpoint membalas hasil contoh:
- `POST /classify` -> hasil tetap (TODO Arya: model baseline asli)
- `POST /analyze-video` -> konsep editing default (`usedFallback: true`), belum memanggil Gemini (TODO Muh. Ali)

## Menjalankan (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload --port 8000
```

- Cek: http://localhost:8000/health
- Dokumentasi otomatis: http://localhost:8000/docs
- Tes: `pytest`

Jika PowerShell menolak mengaktifkan venv: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Struktur

```
app/
  main.py          aplikasi dan router
  config.py        membaca .env
  schemas.py       model data (camelCase di JSON) - samakan dengan openapi.yaml
  routers/         classify, analyze
  services/        classifier, analyzer, fallback
tests/             tes endpoint
```

## Aturan tim

- Jangan commit `.env` atau API key.
- Jalur Gemini wajib punya cadangan: bila gagal/kuota habis/JSON tidak valid, pakai `services/fallback.py`.
- Perubahan format request/response harus diperbarui juga di `jotoast-docs/api/openapi.yaml`.
