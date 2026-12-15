# InsureJev

A minimal fine-tuning package for insurance appeal records, nested from the MedJev code.
It keeps MedJev's module layout (`model`, `records`, `api`, `train`, `evaluate`, `checkpoint`)
but carries no MedJev labels, schema, scripts or data.

## Input format

One JSON object per line (see `insurejev/records.py`):

    {"state": "<text>",
     "questions": {"decision": {"type": "noul", "instructions": "...",
                                "criteria": {"true": "...", "false": "..."},
                                "label": true, "src": "imr-appeals:decision"}}}

Use `text` (not `full_text`) as `state`, because `full_text` contains the outcome.

## Train

    python -m insurejev.train --base Qwen/Qwen3.5-0.8B-Base --out runs/insurejev-0.8b \
        --data <train.jsonl> --val_data <development.jsonl> --dtype fp32 --device mps --wandb 0

`--data` and `--val_data` have no defaults and must be given.

## Evaluate (development only; test stays locked until the end)

    python -m insurejev.evaluate --run runs/insurejev-0.8b --data <dir with split files> --split development
