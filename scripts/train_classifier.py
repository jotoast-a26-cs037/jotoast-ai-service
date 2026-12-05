"""Membandingkan 2 model dengan validasi silang 5-fold, lalu menyimpan yang F1-macro-nya terbaik.

Pakai: python scripts/train_classifier.py --data data/seed_train.csv
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "seed_train.csv"))
    args = ap.parse_args()

    seen, texts, labels, sources = set(), [], [], Counter()
    with open(args.data, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            text, label = row["text"].strip(), row["label"].strip()
            if not text or not label or text.lower() in seen:
                continue  # buang teks kosong dan kembar supaya tidak bocor ke data uji
            seen.add(text.lower())
            texts.append(text)
            labels.append(label)
            sources[row.get("source") or "tidak_diketahui"] += 1

    counts = Counter(labels)
    if len(counts) < 2 or min(counts.values()) < 5:
        raise SystemExit(f"Tiap kelas butuh minimal 5 contoh unik. Sekarang: {dict(counts)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results, preds = {}, {}
    for name, build in MODELS.items():
        preds[name] = cross_val_predict(build(), texts, labels, cv=cv)
        results[name] = round(f1_score(labels, preds[name], average="macro"), 4)

    best = max(results, key=results.get)
    names = sorted(counts)
    metrics = {
        "jumlah_data": len(texts),
        "sumber_data": dict(sources),
        "per_kelas": dict(counts),
        "evaluasi": "validasi silang stratified 5-fold",
        "f1_macro": results,
        "model_terpilih": best,
        "laporan_per_kelas": classification_report(labels, preds[best], output_dict=True, zero_division=0),
        "urutan_label": names,
        "confusion_matrix": confusion_matrix(labels, preds[best], labels=names).tolist(),
        "versi_sklearn": sklearn.__version__,
    }
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    joblib.dump(MODELS[best]().fit(texts, labels), out / "classifier.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Data:", len(texts), dict(sources))
    print("F1-macro (5-fold):", results)
    print("Model terpilih:", best)
    print(classification_report(labels, preds[best], zero_division=0))


if __name__ == "__main__":
    main()
