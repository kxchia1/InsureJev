"""Convert the cleaned IMR appeals splits into InsureJev JSONL.

    .venv/bin/python scripts/convert_imr.py

Reads   data/imr-appeals/clean/train.parquet and test.parquet (from prepare_imr.py)
Writes  data/imr-appeals/jsonl/train.jsonl, development.jsonl, test.jsonl
        and data/imr-appeals/jsonl/stats.json

Split plan:
  * test       -> the cleaned test file, unchanged (locked; read once at the end)
  * development -> ~10% of the cleaned train file, chosen by a deterministic hash of
                  the row's text, so the same row always lands in the same split
  * train      -> the remaining ~90% of cleaned train

Each record uses the row's position in the cleaned file as `idx`, prefixed by the
split name, so it stays unique and stable across re-runs.
"""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

CLEAN = Path("data/imr-appeals/clean")
OUT = Path("data/imr-appeals/jsonl")
DEV_FRACTION = 0.10
SPLIT_SALT = "imr-appeals-v1"   # change to re-shuffle the development split

# ----------------------------------------------------------------------------
# Questions (drafts; see the discussion notes)
# ----------------------------------------------------------------------------

QUESTIONS = {
    "decision": {
        "type": "noul",
        "instructions": "Did the appeal overturn the insurer's denial?",
        "criteria": {
            "true": "The denial was overturned and the service is covered",
            "false": "The denial was upheld",
        },
        "src": "imr-appeals:decision",
    },
    "appeal_type": {
        "type": "choice",
        "instructions": "What is the main reason the insurer denied this request?",
        "criteria": {
            "Medical Necessity": (
                "The insurer denied the service as not medically needed for this patient, "
                "for example because of the patient's condition, the level of care "
                "(such as inpatient admission), or whether it is clinically indicated"),
            "Experimental/Investigational": (
                "The insurer denied the treatment or test as experimental, investigational, "
                "or not yet proven effective for this condition"),
            "Formulary Exception": (
                "The insurer denied a drug or product because it is not on the plan's "
                "formulary, or because of a formulary rule such as step therapy, brand "
                "versus generic, or prior authorisation"),
            "Urgent Care": (
                "The insurer denied care given in an urgent care clinic or emergency room, "
                "or care the enrollee says needed urgent treatment"),
        },
        "src": "imr-appeals:appeal_type",
    },
}

# ----------------------------------------------------------------------------


def split_of(text):
    """Deterministic train/development assignment from the text itself."""
    h = hashlib.sha256(f"{SPLIT_SALT}:{' '.join(text.casefold().split())}".encode()).digest()
    return "development" if int.from_bytes(h[:8], "big") / 2**64 < DEV_FRACTION else "train"


def to_record(row, idx, split):
    qs = {}
    for qid, spec in QUESTIONS.items():
        label = row[qid]
        if spec["type"] == "noul":
            label = label == "Overturned"          # decision: True means overturned
        else:
            if label not in spec["criteria"]:
                raise ValueError(f"row {idx}: {qid}={label!r} is not one of the criteria keys")
        qs[qid] = {
            "type": spec["type"],
            "instructions": spec["instructions"],
            "criteria": spec["criteria"],
            "label": label,
            "src": spec["src"],
        }
    return {"idx": f"{split}-{idx}", "state": row["text"], "questions": qs}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train_rows = pq.read_table(CLEAN / "train.parquet").to_pylist()
    test_rows = pq.read_table(CLEAN / "test.parquet").to_pylist()

    buckets = {"train": [], "development": [], "test": []}
    for i, r in enumerate(train_rows):
        split = split_of(r["text"])
        buckets[split].append(to_record(r, i, split))
    for i, r in enumerate(test_rows):
        buckets["test"].append(to_record(r, i, "test"))

    # the split must not leak: no development or test text may appear in train
    train_keys = {" ".join(r["state"].casefold().split()) for r in buckets["train"]}
    for name in ("development", "test"):
        overlap = sum(" ".join(r["state"].casefold().split()) in train_keys for r in buckets[name])
        if overlap:
            raise SystemExit(f"{name} overlaps train on {overlap} texts; refusing to write")

    stats = {"salt": SPLIT_SALT, "dev_fraction": DEV_FRACTION, "splits": {}}
    for name in ("train", "development", "test"):
        path = OUT / f"{name}.jsonl"
        tmp = path.with_name(path.name + ".part")
        with open(tmp, "w", encoding="utf-8") as f:
            for rec in buckets[name]:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp, path)

        counts = {q: Counter() for q in QUESTIONS}
        for rec in buckets[name]:
            for q, body in rec["questions"].items():
                counts[q][str(body["label"])] += 1
        n = len(buckets[name])
        majority = {q: round(max(c.values()) / sum(c.values()), 4) for q, c in counts.items() if c}
        stats["splits"][name] = {
            "records": n,
            "labels": {q: dict(c) for q, c in counts.items()},
            "majority_baseline": majority,
        }
        print(f"{name:12} {n:6} records  majority={majority}")

    write = OUT / "stats.json.part"
    write.write_text(json.dumps(stats, indent=2))
    os.replace(write, OUT / "stats.json")
    print(f"wrote {OUT}/{{train,development,test}}.jsonl and stats.json")


if __name__ == "__main__":
    main()
