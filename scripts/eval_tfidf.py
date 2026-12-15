"""Train and evaluate a leakage-safe TF-IDF text baseline.

The baseline uses only each record's ``state`` text.  One logistic-regression
classifier is fitted per question id on the training split and evaluated on a
requested split.  It is intentionally independent of the InsureJev model.
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def label(q):
    value = q["label"]
    return str(bool(value)).lower() if q["type"] == "noul" else str(value)


def ece(conf, correct, bins=10):
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & ((conf < hi) if hi < 1 else (conf <= hi))
        if mask.any():
            out += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    train, evaluation = load(args.train), load(os.path.join(args.data, f"{args.split}.jsonl"))
    qids = sorted({qid for r in train for qid in r["questions"]})
    rows = []
    per_question = {}

    # Fit the text representation once and reuse it for every question head.
    # This is both faster and the natural shared-feature TF-IDF baseline.
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000,
                          sublinear_tf=True, dtype=np.float32)
    a = vec.fit_transform([r["state"] for r in train])
    b = vec.transform([r["state"] for r in evaluation])

    for qid in qids:
        train_idx = [i for i, r in enumerate(train) if qid in r["questions"]]
        test_idx = [i for i, r in enumerate(evaluation) if qid in r["questions"]]
        ytr = [label(train[i]["questions"][qid]) for i in train_idx]
        yte = [label(evaluation[i]["questions"][qid]) for i in test_idx]
        clf = LogisticRegression(C=4.0, max_iter=2000, random_state=0,
                                 n_jobs=-1)
        clf.fit(a[train_idx], ytr)
        probs = clf.predict_proba(b[test_idx])
        pred = clf.classes_[probs.argmax(axis=1)]
        correct = pred == np.asarray(yte)
        train_counts = Counter(ytr)
        majority_label, majority_count = train_counts.most_common(1)[0]
        # Baseline accuracy: always predict the training-split majority label
        # on this evaluation split.  Do not divide the train count by eval size.
        majority = sum(y == majority_label for y in yte) / len(yte)
        conf = probs.max(axis=1)
        per_question[qid] = {
            "n": len(yte),
            "accuracy": round(float(accuracy_score(yte, pred)), 4),
            "majority_class": round(majority, 4),
            "majority_label": majority_label,
            "train_majority_fraction": round(majority_count / len(ytr), 4),
            "lift_over_majority": round(float(accuracy_score(yte, pred) - majority), 4),
            "macro_f1": round(float(f1_score(yte, pred, average="macro", zero_division=0)), 4),
            "ece": round(ece(conf, correct), 4),
            "vocabulary": len(vec.vocabulary_),
        }
        for i, gold, p, ps in zip(test_idx, yte, pred, probs):
            r = evaluation[i]
            rows.append({"idx": r.get("idx"), "qid": qid, "gold": gold,
                         "pred": str(p), "confidence": round(float(ps.max()), 6)})

    n = len(rows)
    correct = sum(r["gold"] == r["pred"] for r in rows)
    report = {
        "baseline": "tfidf_logistic_regression",
        "train": args.train,
        "split": args.split,
        "records": len(evaluation),
        "questions": n,
        "micro_accuracy": round(correct / n, 4),
        "macro_accuracy_over_questions": round(float(np.mean([v["accuracy"] for v in per_question.values()])), 4),
        "majority_micro": round(sum(v["majority_class"] * v["n"] for v in per_question.values()) / n, 4),
        "by_question": per_question,
        "settings": {"ngram_range": [1, 2], "min_df": 2, "max_features": 100000,
                     "sublinear_tf": True,
                     "classifier": "LogisticRegression(C=4.0, max_iter=2000, random_state=0)"},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    rows_path = os.path.splitext(args.out)[0] + "-rows.jsonl"
    with open(rows_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(json.dumps(report, indent=2))
    print(f"wrote {args.out}")
    print(f"wrote {rows_path}")


if __name__ == "__main__":
    main()
