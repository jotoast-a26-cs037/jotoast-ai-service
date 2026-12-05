"""Latih ulang classifier dengan caption ASLI Jo Toast + data seed sintetis.

Aturan evaluasi: data sintetis hanya dipakai untuk melatih. Skor dihitung HANYA pada
caption asli, dengan validasi silang stratified 5-fold yang diulang 5 kali (seed berbeda).
Data sintetis yang teksnya sama dengan caption asli dibuang dari data latih.

Pakai: python scripts/train_real.py
Hasil: models/classifier.joblib (format sama dengan train_classifier.py) dan models/metrics.json
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
N_ULANG = 5


def features():
    return FeatureUnion([
        ("kata", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("huruf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])


MODELS = {
    "logistic_regression": lambda: Pipeline(
        [("fitur", features()), ("model", LogisticRegression(C=10, max_iter=2000))]),
    "naive_bayes": lambda: Pipeline(
        [("fitur", features()), ("model", MultinomialNB(alpha=0.3))]),
}


def baca(path, skip=None):
    skip = skip or set()
    seen, texts, labels = set(), [], []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            text, label = row["text"].strip(), row["label"].strip()
            key = text.lower()
            if not text or not label or key in seen or key in skip:
                continue
            seen.add(key)
            texts.append(text)
            labels.append(label)
    return texts, labels


def evaluasi(build, rt, rl, st, sl, seed):
    """Satu putaran 5-fold pada data asli. Data seed (st, sl) selalu ikut melatih."""
    rt, rl = np.array(rt, dtype=object), np.array(rl)
    pred = np.empty(len(rt), dtype=object)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in cv.split(rt, rl):
        model = build().fit(list(rt[tr]) + list(st), list(rl[tr]) + list(sl))
        pred[te] = model.predict(list(rt[te]))
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=str(ROOT / "data" / "caption_asli_berlabel.csv"))
    ap.add_argument("--seed", default=str(ROOT / "data" / "seed_train_v2_4kelas.csv"))
    args = ap.parse_args()

    rt, rl = baca(args.real)
    st, sl = baca(args.seed, skip={t.lower() for t in rt})
    cnt = Counter(rl)
    if min(cnt.values()) < 5:
        raise SystemExit(f"Tiap kelas asli butuh minimal 5 contoh unik. Sekarang: {dict(cnt)}")
    names = sorted(cnt)
    print(f"Caption asli: {len(rt)} {dict(cnt)} | seed sintetis: {len(st)}")

    hasil = {}
    for name, build in MODELS.items():
        for pakai_seed in (True, False):
            skor, semua_pred = [], []
            for r in range(N_ULANG):
                p = evaluasi(build, rt, rl, st if pakai_seed else [], sl if pakai_seed else [], seed=r)
                skor.append(f1_score(rl, p, average="macro"))
                semua_pred.append(p)
            kunci = f"{name}{'+seed' if pakai_seed else ' (hanya data asli)'}"
            hasil[kunci] = {
                "f1_macro_rata2": round(float(np.mean(skor)), 4),
                "f1_macro_min": round(float(np.min(skor)), 4),
                "f1_macro_maks": round(float(np.max(skor)), 4),
                "_pred": semua_pred[0],
            }
            print(f"{kunci:45s} F1-macro rata-rata {hasil[kunci]['f1_macro_rata2']:.3f} "
                  f"(min {hasil[kunci]['f1_macro_min']:.3f}, maks {hasil[kunci]['f1_macro_maks']:.3f})")

    kandidat = {k: v for k, v in hasil.items() if k.endswith("+seed")}
    terbaik = max(kandidat, key=lambda k: kandidat[k]["f1_macro_rata2"])
    nama_model = terbaik.replace("+seed", "")
    pred = hasil[terbaik]["_pred"]
    print("\nModel terpilih:", terbaik)
    print(classification_report(rl, pred, zero_division=0))

    final = MODELS[nama_model]().fit(rt + st, rl + sl)
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    joblib.dump(final, out / "classifier.joblib")
    metrics = {
        "jumlah_data_asli": len(rt),
        "jumlah_data_sintetis": len(st),
        "per_kelas_asli": dict(cnt),
        "evaluasi": f"validasi silang stratified 5-fold x{N_ULANG} ulangan, hanya pada caption asli; "
                    "data sintetis hanya dipakai melatih",
        "f1_macro": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in hasil.items()},
        "model_terpilih": nama_model,
        "laporan_per_kelas": classification_report(rl, pred, output_dict=True, zero_division=0),
        "urutan_label": names,
        "confusion_matrix": confusion_matrix(rl, pred, labels=names).tolist(),
        "versi_sklearn": sklearn.__version__,
        "catatan": "Jumlah data asli kecil, skor tidak stabil antar pembagian data.",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Tersimpan: models/classifier.joblib dan models/metrics.json")


if __name__ == "__main__":
    main()
