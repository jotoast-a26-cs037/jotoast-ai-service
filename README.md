# jotoast-ai-service

Layanan FastAPI untuk klasifikasi kategori konten, analisis video, dan pembuatan konsep editing Jotoast (aplikasi JoReel).
Layanan ini **internal**: hanya dipanggil `jotoast-api`, tidak oleh frontend.
Kontrak API: `jotoast-docs/api/openapi.yaml` (bagian Layanan AI).

## 1. Masalah yang diselesaikan

Pemilik Jotoast (UMKM F&B di sekitar kampus) kesulitan membuat konten Instagram dan TikTok secara rutin. Layanan ini membantu dua hal:

1. **Klasifikasi kategori konten.** Model membaca teks (caption atau deskripsi menu) dan menentukan kategori kontennya, misalnya menu produk atau info operasional. Hasilnya dipakai agar naskah, caption, dan konsep editing mengikuti kategori dan gaya bahasa Jotoast.
2. **Analisis video dan konsep editing (Gemini API).** Gemini membaca klip video mentah milik Jotoast dan menyusun konsep editing berformat JSON (urutan klip, waktu potong, teks, transisi, durasi), naskah, dan caption. AI hanya memilih dan menyusun footage asli, tidak membuat video dari nol.

## 2. Status

- `POST /classify`: memakai model klasifikasi hasil pelatihan (`models/classifier.joblib`).
- `POST /analyze-video`: memanggil Gemini API. Bila Gemini gagal, kuota habis, atau JSON tidak valid, sistem memakai konsep editing default dari `services/fallback.py` (`usedFallback: true`).

## 3. Data dan sumbernya

| Data | Jenis | Sumber | Fungsi |
|---|---|---|---|
| `data/caption_asli_berlabel.csv` | Primer (UMKM) | 38 caption asli Jotoast: 36 dari Instagram dan 2 dari TikTok. Disalin manual oleh tim dari postingan akun Jotoast; kolom `source` mencatat asalnya. Dilabeli manual oleh Erlangga, Rahma, dan Titi | Evaluasi model dan data latih. **Satu-satunya data uji** |
| `data/seed_train.csv` | Sintetis | Dibuat tim berdasarkan menu Jotoast, dibantu AI (`scripts/buat_seed.py`) | Latih model versi awal |
| `data/seed_train_v2_4kelas.csv` | Sintetis | Dibuat tim berdasarkan menu Jotoast, dibantu AI, disederhanakan menjadi 4 kelas | Tambahan data latih pada `train_real.py` |
| `data/caption_asli.csv` | - | Berkas kosong (hanya header), tidak dipakai | - |

Catatan: data sintetis **tidak pernah dipakai sebagai data uji**. Skor model dihitung hanya pada caption asli.

Label empat kelas (`menu_produk`, `promo`, `info_operasional`, `momen_ajakan`) diberikan manual oleh Erlangga, Rahma, dan Titi. Jumlah caption per sumber dapat dilihat dari kolom `source`.

> **File percobaan awal vs model akhir:** `data/seed_train.csv` (7 kelas, 84 contoh) dan `scripts/train_classifier.py` adalah percobaan awal dan **tidak dipakai model akhir**. Model akhir dilatih oleh `scripts/train_real.py` dengan `data/seed_train_v2_4kelas.csv` (60 contoh sintetis, 4 kelas × 15) dan dievaluasi pada 38 caption asli di `data/caption_asli_berlabel.csv`.

## 4. Preprocessing

Dilakukan di `scripts/train_classifier.py` dan `scripts/train_real.py`:

1. Baca CSV (UTF-8, `utf-8-sig`), buang spasi di awal dan akhir teks serta label.
2. Buang baris dengan teks atau label kosong.
3. Buang teks kembar (tanpa membedakan huruf besar atau kecil), supaya teks yang sama tidak muncul di data latih dan data uji.
4. Pada `train_real.py`, buang data sintetis yang teksnya sama dengan caption asli.
5. Pemeriksaan jumlah: tiap kelas butuh minimal 5 contoh unik.
6. Fitur teks: gabungan TF-IDF kata (unigram dan bigram) dan TF-IDF karakter (n-gram 3 sampai 5, `char_wb`), dengan `sublinear_tf`.

## 5. Model dan perbandingan

Dua model dibandingkan dengan fitur dan metrik yang sama (F1-macro):

- **Logistic Regression** (`C=10`)
- **Multinomial Naive Bayes** (`alpha=0.3`)

Pada `train_real.py`, tiap model diuji dua konfigurasi: dilatih dengan data sintetis ditambah caption asli (`+seed`), dan hanya dengan caption asli. Evaluasi memakai validasi silang stratified 5-fold yang diulang 5 kali dengan seed berbeda. Data sintetis selalu ikut melatih, tetapi skor dihitung hanya pada caption asli.

Model terbaik dipilih dari konfigurasi `+seed` dengan F1-macro rata-rata tertinggi, lalu dilatih ulang pada seluruh data dan disimpan ke `models/classifier.joblib`.

<!-- METRIK:MULAI -->
**Data uji:** 38 contoh. Evaluasi: validasi silang stratified 5-fold x5 ulangan, hanya pada caption asli; data sintetis hanya dipakai melatih.
Data sintetis pada pelatihan: 60 contoh (tidak dipakai sebagai data uji).

**Jumlah contoh per kelas:** `info_operasional` 11, `menu_produk` 12, `momen_ajakan` 9, `promo` 6

**Perbandingan model (F1-macro):**

| Model / konfigurasi | F1-macro rata-rata | Min | Maks |
|---|---|---|---|
| logistic_regression+seed | 0,804 | 0,765 | 0,841 |
| logistic_regression (hanya data asli) | 0,570 | 0,473 | 0,674 |
| naive_bayes+seed | 0,765 | 0,753 | 0,783 |
| naive_bayes (hanya data asli) | 0,681 | 0,538 | 0,762 |

**Model terpilih:** `logistic_regression`. Dipilih karena F1-macro rata-rata tertinggi di antara model yang dibandingkan pada data uji yang sama.

**Hasil per kelas (model terpilih):**

| Kelas | Precision | Recall | F1 | Jumlah |
|---|---|---|---|---|
| info_operasional | 0,846 | 1,000 | 0,917 | 11 |
| menu_produk | 0,833 | 0,833 | 0,833 | 12 |
| momen_ajakan | 0,750 | 0,667 | 0,706 | 9 |
| promo | 1,000 | 0,833 | 0,909 | 6 |

Catatan: Jumlah data asli kecil, skor tidak stabil antar pembagian data.
<!-- METRIK:SELESAI -->

Catatan: tabel "Hasil per kelas" berasal dari satu putaran validasi silang, sehingga rata-ratanya (0,841) lebih tinggi dari F1-macro rata-rata 25 putaran (0,804). Gunakan 0,804 sebagai angka utama.

## 6. Pengaruh augmentasi data sintetis

Data sintetis dipakai sebagai tambahan data latih. Pengaruhnya terlihat pada tabel perbandingan di atas: baris `+seed` (dengan data sintetis) dibandingkan dengan baris `(hanya data asli)`.

## 7. Melatih ulang

```powershell
python scripts/train_real.py        # caption asli + data sintetis
python scripts/train_classifier.py --data data/seed_train.csv   # hanya data sintetis, validasi silang
python scripts/isi_readme_metrik.py # perbarui tabel hasil di README
```

Hasil: `models/classifier.joblib` dan `models/metrics.json`.

## 8. Penanganan kegagalan

- Gemini gagal, kuota habis, atau JSON tidak valid: sistem memakai konsep editing default per kategori dari `services/fallback.py`, sehingga video tetap jadi.
- Prompt terstruktur dengan aturan per tujuan promosi ada di `app/services/analyzer.py`.

## 9. Menjalankan (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload --port 8000
```

- Cek: http://localhost:8000/health
- Dokumentasi API yang bisa dicoba langsung: http://localhost:8000/docs
- Tes: `pytest`

Jika PowerShell menolak mengaktifkan venv: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## 10. Struktur

```
app/
  main.py          aplikasi dan router
  config.py        membaca .env
  schemas.py       model data (camelCase di JSON), samakan dengan openapi.yaml
  routers/         classify, analyze
  services/        classifier, analyzer, fallback, storage
data/              data latih dan data uji (lihat bagian 3)
models/            classifier.joblib dan metrics.json
scripts/           buat_seed, train_classifier, train_real, isi_readme_metrik
tests/             tes endpoint dan classifier
```

## 11. Keterbatasan

- Caption asli jumlahnya kecil (38), sehingga skor tidak stabil antar pembagian data. Skor jangan dibaca sebagai performa pasti pada seluruh konten Jotoast.
- Sebagian besar caption asli berasal dari Instagram (36 dari 38); caption TikTok hanya 2, jadi model belum teruji pada gaya caption TikTok.
- Data sintetis dibuat tim dan tidak mewakili caption sebenarnya.
- Model open-source generatif (mis. lewat Ollama) belum dikerjakan; Gemini menjadi jalur utama.

## 12. Library dan layanan yang dipakai

Daftar lengkap versi ada di `requirements.txt`. Utama: FastAPI, Uvicorn, Pydantic, scikit-learn (TF-IDF, Logistic Regression, Naive Bayes), joblib, NumPy, pytest, dan Gemini API (Google) untuk analisis video, naskah, caption, dan narasi suara.

## 13. Aturan tim

- Jangan commit `.env` atau API key.
- Jalur Gemini wajib punya cadangan: bila gagal, kuota habis, atau JSON tidak valid, pakai `services/fallback.py`.
- Perubahan format request atau response harus diperbarui juga di `jotoast-docs/api/openapi.yaml`.