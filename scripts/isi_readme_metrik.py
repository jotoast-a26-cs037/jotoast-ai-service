"""Mengisi bagian metrik di README.md dari models/metrics.json.

Pakai: python scripts/isi_readme_metrik.py
Mendukung format metrics.json dari train_real.py maupun train_classifier.py.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MULAI, SELESAI = "<!-- METRIK:MULAI -->", "<!-- METRIK:SELESAI -->"


def fmt(x):
    return f"{x:.3f}".replace(".", ",")


def bangun(m):
    out = []
    asli = m.get("jumlah_data_asli", m.get("jumlah_data"))
    per_kelas = m.get("per_kelas_asli", m.get("per_kelas", {}))
    out.append(f"**Data uji:** {asli} contoh. Evaluasi: {m.get('evaluasi', '-')}.")
    if "jumlah_data_sintetis" in m:
        out.append(f"Data sintetis pada pelatihan: {m['jumlah_data_sintetis']} contoh (tidak dipakai sebagai data uji).")
    out.append("")
    out.append("**Jumlah contoh per kelas:** " + ", ".join(f"`{k}` {v}" for k, v in per_kelas.items()))
    out.append("")
    out.append("**Perbandingan model (F1-macro):**")
    out.append("")
    f1 = m["f1_macro"]
    if all(isinstance(v, dict) for v in f1.values()):
        out.append("| Model / konfigurasi | F1-macro rata-rata | Min | Maks |")
        out.append("|---|---|---|---|")
        for k, v in f1.items():
            out.append(f"| {k} | {fmt(v['f1_macro_rata2'])} | {fmt(v['f1_macro_min'])} | {fmt(v['f1_macro_maks'])} |")
    else:
        out.append("| Model | F1-macro |")
        out.append("|---|---|")
        for k, v in f1.items():
            out.append(f"| {k} | {fmt(v)} |")
    out.append("")
    out.append(f"**Model terpilih:** `{m['model_terpilih']}`. Dipilih karena F1-macro rata-rata tertinggi di antara model yang dibandingkan pada data uji yang sama.")
    out.append("")
    lap = m.get("laporan_per_kelas", {})
    out.append("**Hasil per kelas (model terpilih):**")
    out.append("")
    out.append("| Kelas | Precision | Recall | F1 | Jumlah |")
    out.append("|---|---|---|---|---|")
    for k in m.get("urutan_label", []):
        r = lap.get(k)
        if r:
            out.append(f"| {k} | {fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1-score'])} | {int(r['support'])} |")
    if m.get("catatan"):
        out.append("")
        out.append(f"Catatan: {m['catatan']}")
    return "\n".join(out)


def main():
    m = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
    path = ROOT / "README.md"
    teks = path.read_text(encoding="utf-8")
    a, b = teks.find(MULAI), teks.find(SELESAI)
    if a < 0 or b < 0:
        raise SystemExit("Penanda METRIK tidak ditemukan di README.md")
    baru = teks[: a + len(MULAI)] + "\n" + bangun(m) + "\n" + teks[b:]
    path.write_text(baru, encoding="utf-8")
    print("README.md diperbarui dari models/metrics.json")


if __name__ == "__main__":
    main()