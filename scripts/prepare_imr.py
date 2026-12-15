"""Download Persius/imr-appeals at a pinned revision, run checks, and write cleaned splits.

    .venv/bin/python scripts/prepare_imr.py

Stage 1 (raw):   data/imr-appeals/{train,test}-*.parquet and checks.json
Stage 2 (clean): data/imr-appeals/clean/{train,test}.parquet and clean_report.json

Cleaning, in order, per split:
  1. Normalise appeal_type: "Medical necessity" -> "Medical Necessity";
     "Experimental" -> "Experimental/Investigational".
  2. Leakage: drop rows whose `text` matches the outcome-word detector.
     (`full_text` is reported but not filtered: it is not the model input.)
  3. Duplicates, grouped by whitespace- and case-normalised `text`:
       train: drop every row in a group whose decision labels disagree; keep one
              copy of the rest.
       test:  drop every row in any duplicated group, whatever the labels say.
  4. Rare categories: keep only appeal types with at least MIN_TYPE_ROWS rows in
     the cleaned train split, and apply that same list to test.

Idempotent at both stages. A raw file is re-downloaded only if it is missing or
its fingerprint differs from checks.json. Cleaned files are rebuilt only if the
raw fingerprints, the CLEAN_VERSION, or any cleaned file's fingerprint has changed.
"""
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "Persius/imr-appeals"
REVISION = "c68b70e0faf74cd2b5731ea02ad7ba7d99a11b8b"   # pinned so re-runs see the same rows
FILES = ["train-00000-of-00001.parquet", "test-00000-of-00001.parquet"]

OUT = Path("data/imr-appeals")
CHECKS = OUT / "checks.json"
CLEAN = OUT / "clean"
CLEAN_REPORT = CLEAN / "clean_report.json"
CLEAN_VERSION = 3          # bump when the cleaning rules change, to force a rebuild

MERGE = {
    "Medical necessity": "Medical Necessity",
    "Experimental": "Experimental/Investigational",
}
MIN_TYPE_ROWS = 50

OUTCOME = re.compile(r"\b(overturned|upheld|overturn|uphold|reversed|affirmed)\b", re.I)


# --------------------------------------------------------------------------- #
# stage 1: download and raw checks
# --------------------------------------------------------------------------- #

def fingerprint(path):
    """Size and SHA-256 of a file, read in 1 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": h.hexdigest()}


def write_atomic(path, data):
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(data)
    os.replace(tmp, path)


def load_saved():
    """The saved checks, or None if there are none or they are from another revision."""
    if not CHECKS.exists():
        return None
    saved = json.loads(CHECKS.read_text())
    if saved.get("revision") != REVISION:
        print(f"{CHECKS} was made from revision {saved.get('revision')}; regenerating")
        return None
    return saved


def download(saved):
    """Make sure both Parquet files are present and match the pinned revision.
    Returns {filename: fingerprint} for the files as they are on disk now."""
    OUT.mkdir(parents=True, exist_ok=True)
    recorded = (saved or {}).get("files", {})
    files = {}
    for name in FILES:
        dest = OUT / name
        if dest.exists():
            current = fingerprint(dest)
            if recorded.get(name) == current:
                print(f"intact, skipping download: {dest} ({current['bytes'] / 2**20:.1f} MB)")
                files[name] = current
                continue
            print(f"{dest} does not match its recorded fingerprint; downloading again")
        cached = hf_hub_download(repo_id=REPO, repo_type="dataset", revision=REVISION,
                                 filename=f"data/{name}")
        tmp = dest.with_name(dest.name + ".part")
        shutil.copyfile(cached, tmp)
        os.replace(tmp, dest)
        files[name] = fingerprint(dest)
        print(f"downloaded {name} ({files[name]['bytes'] / 2**20:.1f} MB)")
    return files


def check(path):
    table = pq.read_table(path).to_pylist()
    n = len(table)
    report = {"rows": n, "columns": sorted(table[0].keys()) if n else []}

    report["decision"] = dict(Counter(r["decision"] for r in table))
    report["appeal_type"] = dict(Counter(r["appeal_type"] for r in table))

    report["null_or_empty"] = {
        col: sum(1 for r in table if r[col] in (None, "") or (isinstance(r[col], str) and not r[col].strip()))
        for col in ("text", "decision", "appeal_type", "full_text")
    }

    report["outcome_words"] = {
        "text": sum(1 for r in table if OUTCOME.search(r["text"] or "")),
        "full_text": sum(1 for r in table if OUTCOME.search(r["full_text"] or "")),
    }

    texts = Counter((r["text"] or "").strip() for r in table)
    report["duplicate_text_rows"] = sum(c - 1 for c in texts.values() if c > 1)
    return report


def print_summary(split, s):
    print(f"\n[{split}] rows={s['rows']}")
    print(f"  decision:    {s['decision']}")
    print(f"  appeal_type: {s['appeal_type']}")
    print(f"  outcome words: {s['outcome_words']}")
    print(f"  null/empty:    {s['null_or_empty']}")
    print(f"  duplicate text rows: {s['duplicate_text_rows']}")


# --------------------------------------------------------------------------- #
# stage 2: cleaning
# --------------------------------------------------------------------------- #

def key(text):
    """Duplicate key: case- and whitespace-insensitive."""
    return " ".join((text or "").casefold().split())


def relabel(rows):
    changed = 0
    for r in rows:
        new = MERGE.get(r["appeal_type"], r["appeal_type"])
        if new != r["appeal_type"]:
            r["appeal_type"] = new
            changed += 1
    return rows, changed


def drop_leaks(rows):
    """Drop rows whose text matches the outcome detector. Returns kept rows, the
    dropped count, and which terms matched (so a broad term like 'affirmed' can be
    checked for false positives)."""
    kept, terms, dropped = [], Counter(), 0
    for r in rows:
        hits = OUTCOME.findall(r["text"] or "")
        if hits:
            dropped += 1
            terms.update(h.lower() for h in hits)
        else:
            kept.append(r)
    return kept, dropped, terms


def dedupe(rows):
    """Drop every row in a duplicate group whose decisions disagree; keep the first
    copy of every agreeing group. Preserves file order."""
    decisions, first = defaultdict(set), {}
    for i, r in enumerate(rows):
        k = key(r["text"])
        decisions[k].add(r["decision"])
        first.setdefault(k, i)
    kept, conflict, extra = [], 0, 0
    for i, r in enumerate(rows):
        k = key(r["text"])
        if len(decisions[k]) > 1:
            conflict += 1
        elif first[k] != i:
            extra += 1
        else:
            kept.append(r)
    return kept, conflict, extra


def drop_all_duplicates(rows):
    """Drop every row whose text occurs more than once, including the first copy.
    Used for test, so no duplicated text can inflate the reported score."""
    counts = Counter(key(r["text"]) for r in rows)
    kept = [r for r in rows if counts[key(r["text"])] == 1]
    return kept, len(rows) - len(kept)


def drop_train_overlap(rows, train_keys):
    """Drop test rows whose text also appears in cleaned train, so no test answer is
    visible during training."""
    kept = [r for r in rows if key(r["text"]) not in train_keys]
    return kept, len(rows) - len(kept)


def filter_types(rows, keep):
    kept = [r for r in rows if r["appeal_type"] in keep]
    return kept, len(rows) - len(kept)


def clean_split(name, rows, keep=None):
    steps = {"input": len(rows)}
    rows, steps["relabelled"] = relabel(rows)
    rows, steps["leak_dropped_text"], terms = drop_leaks(rows)
    steps["leak_terms"] = dict(terms.most_common())
    # full_text is reported, not filtered
    steps["full_text_outcome_rows_kept"] = sum(1 for r in rows if OUTCOME.search(r["full_text"] or ""))
    if name == "test":
        # test: every duplicated text goes, both copies, whatever the labels say
        rows, steps["duplicate_all_dropped"] = drop_all_duplicates(rows)
        steps["duplicate_conflict_dropped"] = steps["duplicate_extra_dropped"] = 0
    else:
        # train: conflicting groups go entirely, agreeing groups keep one copy
        rows, steps["duplicate_conflict_dropped"], steps["duplicate_extra_dropped"] = dedupe(rows)
        steps["duplicate_all_dropped"] = 0
    if keep is None:
        counts = Counter(r["appeal_type"] for r in rows)
        keep = {t for t, c in counts.items() if c >= MIN_TYPE_ROWS}
    rows, steps["rare_type_dropped"] = filter_types(rows, keep)
    steps["output"] = len(rows)
    steps["keep_types"] = sorted(keep)
    return rows, steps, keep


def fingerprints_match(recorded, base):
    """True if every recorded cleaned file still exists and matches its fingerprint."""
    for split, fp in recorded.items():
        p = base / f"{split}.parquet"
        if not p.exists() or fingerprint(p) != fp:
            return False
    return True


def clean(files):
    want_input = {"version": CLEAN_VERSION, "raw_files": files}
    if CLEAN_REPORT.exists():
        saved = json.loads(CLEAN_REPORT.read_text())
        if saved.get("input") == want_input and fingerprints_match(saved.get("outputs", {}), CLEAN):
            print(f"\nexists, using saved cleaned splits: {CLEAN}")
            return saved

    CLEAN.mkdir(parents=True, exist_ok=True)
    tables = {n: pq.read_table(OUT / f) for n, f in zip(("train", "test"), FILES)}
    rows = {n: t.to_pylist() for n, t in tables.items()}

    train_rows, train_steps, keep = clean_split("train", rows["train"])
    test_rows, test_steps, _ = clean_split("test", rows["test"], keep=keep)

    # cross-split: applied after both splits are cleaned, so the train side is final
    train_keys = {key(r["text"]) for r in train_rows}
    test_rows, test_steps["train_overlap_dropped"] = drop_train_overlap(test_rows, train_keys)
    test_steps["output"] = len(test_rows)

    outputs = {}
    for split, data in (("train", train_rows), ("test", test_rows)):
        path = CLEAN / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(data, schema=tables[split].schema), path)
        outputs[split] = fingerprint(path)

    report = {
        "input": want_input,
        "outputs": outputs,
        "steps": {"train": train_steps, "test": test_steps},
        "cross_split_text_overlap": sum(1 for r in test_rows if key(r["text"]) in train_keys),  # should be 0
        "label_counts": {
            "train": {"decision": dict(Counter(r["decision"] for r in train_rows)),
                      "appeal_type": dict(Counter(r["appeal_type"] for r in train_rows))},
            "test": {"decision": dict(Counter(r["decision"] for r in test_rows)),
                     "appeal_type": dict(Counter(r["appeal_type"] for r in test_rows))},
        },
    }
    write_atomic(CLEAN_REPORT, json.dumps(report, indent=2))
    return report


def print_clean(report):
    for split in ("train", "test"):
        s = report["steps"][split]
        print(f"\n[clean {split}] {s['input']} -> {s['output']}")
        print(f"  relabelled:                  {s['relabelled']}")
        print(f"  dropped, outcome word in text: {s['leak_dropped_text']}  terms={s['leak_terms']}")
        print(f"  full_text outcome rows kept:   {s['full_text_outcome_rows_kept']} (not filtered)")
        print(f"  dropped, conflicting duplicate: {s['duplicate_conflict_dropped']}")
        print(f"  dropped, extra agreeing copy:   {s['duplicate_extra_dropped']}")
        print(f"  dropped, all copies of a duplicated text (test): {s['duplicate_all_dropped']}")
        print(f"  dropped, rare appeal type:      {s['rare_type_dropped']}")
        print(f"  kept appeal types:              {s['keep_types']}")
    print(f"\n[clean test] dropped, text also in cleaned train: {report['steps']['test']['train_overlap_dropped']}")
    print(f"test rows whose text still appears in cleaned train: {report['cross_split_text_overlap']} (should be 0)")
    print(f"wrote {CLEAN}/train.parquet, {CLEAN}/test.parquet, {CLEAN_REPORT}")


# --------------------------------------------------------------------------- #

def main():
    saved = load_saved()
    files = download(saved)

    if saved and saved.get("files") == files:
        print(f"\nexists, using saved checks: {CHECKS}")
        for split in ("train", "test"):
            print_summary(split, saved[split])
    else:
        summary = {}
        for name in FILES:
            split = name.split("-")[0]
            summary[split] = check(OUT / name)
            print_summary(split, summary[split])
        summary["revision"] = REVISION
        summary["files"] = files
        write_atomic(CHECKS, json.dumps(summary, indent=2))
        print(f"\nwrote {CHECKS}")

    report = clean(files)
    print_clean(report)


if __name__ == "__main__":
    main()
