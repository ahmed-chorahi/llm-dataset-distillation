"""Shrink an instruction dataset (JSONL) by filtering and diverse selection."""
import argparse
import json
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def text_of(row):
    return f"{row.get('instruction', '')} {row.get('output', '')}".strip()


def clean(rows, min_words=4):
    """Drop rows with an empty answer, very short rows and exact duplicates."""
    seen, kept = set(), []
    for row in rows:
        key = re.sub(r"\s+", " ", text_of(row).lower())
        if not str(row.get("output", "")).strip() or len(key.split()) < min_words:
            continue
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept


def select(rows, k):
    """Greedy k-center: repeatedly take the row least similar to those chosen."""
    if k >= len(rows):
        return rows
    x = TfidfVectorizer().fit_transform([text_of(r) for r in rows])
    chosen = [0]
    nearest = (x @ x[0].T).toarray().ravel()
    nearest[0] = np.inf
    while len(chosen) < k:
        i = int(np.argmin(nearest))
        chosen.append(i)
        nearest = np.maximum(nearest, (x @ x[i].T).toarray().ravel())
        nearest[i] = np.inf
    return [rows[i] for i in sorted(chosen)]


def distill(rows, compression=0.4):
    """Return (selected rows, stats). compression is the share to remove."""
    if not 0 <= compression < 1:
        raise ValueError("compression must be in [0, 1)")
    if not rows:
        raise ValueError("dataset is empty")
    cleaned = clean(rows)
    result = select(cleaned, max(1, round(len(rows) * (1 - compression)))) if cleaned else []
    stats = {"input": len(rows), "after_cleaning": len(cleaned), "output": len(result),
             "compression": round(1 - len(result) / len(rows), 3)}
    return result, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--compression", type=float, default=0.4)
    a = p.parse_args()
    with open(a.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    result, stats = distill(rows, a.compression)
    with open(a.output, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in result)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
