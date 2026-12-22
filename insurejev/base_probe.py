"""Zero-shot Qwen base-model probe for InsureJev.

Reads next-token logits for option letters (A, B, C, ...) rather than loading
the InsureJev adapter or pointer head. This is the untuned-base comparison.
"""
import argparse
import json
import os
import time
from collections import Counter, defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LETTERS = "ABCDEFGHIJKLMNOP"


def options(q):
    if q["type"] == "noul":
        keys = ["false", "true"]
        desc = [q["criteria"][k] for k in keys]
        gold = str(bool(q["label"])).lower()
    elif q["type"] == "score":
        keys = [str(i) for i in range(len(q["criteria"]))]
        desc = list(q["criteria"])
        gold = str(q["label"])
    else:
        keys = list(q["criteria"])
        desc = [q["criteria"][k] or k for k in keys]
        gold = str(q["label"])
    return keys, desc, gold


def build_prompt(state, q):
    keys, desc, gold = options(q)
    body = "\n".join(f"{LETTERS[i]}. {d}" for i, d in enumerate(desc))
    return f"{state}\n{q['instructions']}\n{body}\nAnswer:", keys, gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/imr-appeals/jsonl")
    ap.add_argument("--split", default="development")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-note-tokens", type=int, default=2048)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("refusing to read the test split without --allow-test")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    letter_ids = [tok.encode(" " + x, add_special_tokens=False)[0] for x in LETTERS]
    if len(set(letter_ids)) != len(letter_ids):
        raise ValueError("answer-slot tokens collide")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(args.device).eval()
    items, qtypes = [], {}
    with open(os.path.join(args.data, f"{args.split}.jsonl")) as f:
        for n, line in enumerate(f):
            if args.limit and n >= args.limit:
                break
            rec = json.loads(line)
            state = rec["state"]
            ids = tok(state, add_special_tokens=False)["input_ids"]
            if len(ids) > args.max_note_tokens:
                state = tok.decode(ids[:args.max_note_tokens])
            for qid, q in rec["questions"].items():
                prompt, keys, gold = build_prompt(state, q)
                qtypes[qid] = q["type"]
                items.append({"idx": rec.get("idx"), "qid": qid, "type": q["type"],
                              "keys": keys, "label": keys.index(gold), "prompt": prompt})

    order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt"]))
    with torch.no_grad():
        for start in range(0, len(order), args.batch_size):
            chunk = [items[i] for i in order[start:start + args.batch_size]]
            enc = tok([x["prompt"] for x in chunk], return_tensors="pt", padding=True,
                      add_special_tokens=True).to(args.device)
            last = enc["attention_mask"].sum(1) - 1
            hidden = model.model(input_ids=enc["input_ids"],
                                 attention_mask=enc["attention_mask"]).last_hidden_state
            logits = model.lm_head(hidden[torch.arange(len(chunk), device=args.device), last]).float()
            for item, row in zip(chunk, logits):
                k = len(item["keys"])
                p = torch.softmax(row[letter_ids[:k]], -1).cpu().tolist()
                item["probs"] = p
                item["pred"] = int(max(range(k), key=p.__getitem__))
            done = min(start + args.batch_size, len(order))
            if done == len(order) or done % (args.batch_size * 100) == 0:
                print(f"{done}/{len(order)} items", flush=True)

    by_q = defaultdict(list)
    for x in items:
        by_q[x["qid"]].append(x)
    per_q, by_type = {}, {}
    for qid, xs in sorted(by_q.items()):
        correct = [x["pred"] == x["label"] for x in xs]
        majority = max(Counter(x["label"] for x in xs).values()) / len(xs)
        brier = [sum((p - (i == x["label"])) ** 2 for i, p in enumerate(x["probs"])) for x in xs]
        per_q[qid] = {"type": qtypes[qid], "n": len(xs),
                      "accuracy": round(sum(correct) / len(xs), 4),
                      "majority_class": round(majority, 4),
                      "brier": round(sum(brier) / len(xs), 4)}
    total = len(items)
    for typ in sorted(set(qtypes.values())):
        xs = [x for x in items if x["type"] == typ]
        by_type[typ] = {"questions": len({x["qid"] for x in xs}), "n": len(xs),
                        "micro_accuracy": round(sum(x["pred"] == x["label"] for x in xs) / len(xs), 4)}
    report = {"model": args.model, "split": args.split, "readout": "zero-shot next-token letter logits",
              "records": len({x["idx"] for x in items}), "questions": total,
              "micro_accuracy": round(sum(x["pred"] == x["label"] for x in items) / total, 4),
              "brier": round(sum(sum((p - (i == x["label"])) ** 2 for i, p in enumerate(x["probs"])) for x in items) / total, 4),
              "by_type": by_type, "by_question": per_q,
              "max_note_tokens": args.max_note_tokens, "device": args.device,
              "wall_seconds": round(time.time() - t0, 1)}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.out, "rows.jsonl"), "w") as f:
        for x in items:
            f.write(json.dumps({k: x[k] for k in ("idx", "qid", "type", "keys", "label", "pred", "probs")}) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
