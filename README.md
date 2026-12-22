# InsureJev

InsureJev is a LoRA-fine-tuned, pointer-head decision model for structured
insurance medical-review appeal records. It predicts a fixed set of typed
answers without generating free-form text:

- `decision`: whether the appeal overturned the insurer's denial (`noul`)
- `appeal_type`: the main reason for the denial (`choice`)

The implementation uses a causal language-model backbone, a LoRA adapter, and a
small pointer head that scores each permitted answer.

## Data source and preparation

The source data is the public [Persius/imr-appeals dataset](https://huggingface.co/datasets/Persius/imr-appeals).
The preparation script downloads and fingerprints the source files used for the
run.

Each source record contains an appeal narrative in `text`, labels for the
decision and denial reason, and a `full_text` field. InsureJev uses only `text`:
`full_text` can contain the outcome and must not be used as model input.

Run the preparation pipeline from the repository root:

```bash
.venv/bin/python scripts/prepare_imr.py
.venv/bin/python scripts/convert_imr.py
```

`prepare_imr.py`:

1. Downloads and fingerprints the train/test Parquet files.
2. Normalizes appeal-type names.
3. Removes outcome-word leakage from the model-input text.
4. Removes duplicate and conflicting records.
5. Removes test text that overlaps the cleaned training text.
6. Applies the rare-category filter learned from the training split to test.

`convert_imr.py` then writes JSONL files under `data/imr-appeals/jsonl/`:

- `train.jsonl`: 90% of the cleaned training source, approximately
- `development.jsonl`: a deterministic 10% holdout from the cleaned training source
- `test.jsonl`: the cleaned, held-out test source

The development split is selected by a deterministic hash of the record text.
The test split is not used for training or checkpoint selection and is only read
after development selection is complete.

## Training

The main run used Qwen3.5-0.8B-Base with FP32 on MPS:

```bash
caffeinate -i .venv/bin/python -m insurejev.train \
  --base Qwen/Qwen3.5-0.8B-Base \
  --out runs/insurejev-0.8b \
  --dtype fp32 \
  --device mps \
  --data data/imr-appeals/jsonl/train.jsonl \
  --val_data data/imr-appeals/jsonl/development.jsonl \
  --epochs 2 \
  --questions_per_record 0 \
  --batch 2 \
  --accum 4 \
  --checkpointing 0 \
  --lr 1e-4 \
  --max_state 2048 \
  --val_every 250 \
  --val_records 400 \
  --save_every 500 \
  --log_every 25 \
  --wandb 0
```

On the development laptop, this run took approximately **three days** to
complete. The reference machine was a **MacBook Pro (base M5, 32 GB of unified memory)**, using the MPS backend.

Important settings from the recorded run:

- 53,812 training records
- 107,624 labelled questions
- LoRA rank 16
- Effective batch size 8 (`batch 2 × accumulation 4`)
- Two epochs, 13,454 optimizer steps planned
- Validation every 250 steps on 400 development records
- Checkpoint every 500 steps
- Seed 0

The latest saved checkpoint is:

```text
runs/insurejev-0.8b/step-7500
```

## Evaluation

Development evaluation, used for checkpoint selection:

```bash
.venv/bin/python -m insurejev.evaluate \
  --run runs/insurejev-0.8b/step-7500 \
  --data data/imr-appeals/jsonl \
  --split development \
  --device mps \
  --dtype fp32 \
  --out runs/insurejev-0.8b/step-7500/eval-development.json
```

Final evaluation on the untouched test set:

```bash
caffeinate -dimsu .venv/bin/python -m insurejev.evaluate \
  --run runs/insurejev-0.8b/step-7500 \
  --data data/imr-appeals/jsonl \
  --split test \
  --allow-test \
  --device mps \
  --dtype fp32 \
  --out runs/insurejev-0.8b/step-7500/eval-test.json
```

Do not pass `--limit` for the final result. The test set contains 9,723 records
and 19,446 labelled questions.

## Untuned base-model comparison

The repository also contains an adapted zero-shot letter-logit probe in
`insurejev/base_probe.py`. It uses the raw Qwen base model, with no InsureJev
adapter or pointer head. For each question it constructs a prompt with options
labelled `A`, `B`, `C`, and so on, then reads the next-token logits for those
letters.

Run it with the cached base model:

```bash
caffeinate -dimsu .venv/bin/python -m insurejev.base_probe \
  --model Qwen/Qwen3.5-0.8B-Base \
  --data data/imr-appeals/jsonl \
  --split test \
  --allow-test \
  --device mps \
  --batch-size 4 \
  --max-note-tokens 2048 \
  --out runs/base-probe-0.8b-test
```

Transformers will reuse the local Hugging Face cache automatically. A local
model directory can also be supplied.

## Example

Here is a concrete example from the test set where the model reads the appeal text once and returns a probability distribution for each typed question.

Input text:

```text
A 67-year-old male enrollee has requested reimbursement for inpatient stay
provided from 1/02/19 through 1/03/19. The Health Insurer has denied this
request and reported that the services at issue were not medically necessary
for the treatment of the enrollees medical condition.

patient did not present with hemodynamic instability, renal failure, severe
obstruction, sepsis or unstable medical problems
```

Actual output:

```jsonl
{
  "qid": "decision",
  "type": "noul",
  "gold": "false",
  "pred": "false",
  "probs": {
    "false": 0.979699,
    "true": 0.020301
  }
}
{
  "qid": "appeal_type",
  "type": "choice",
  "gold": "Medical Necessity",
  "pred": "Medical Necessity",
  "probs": {
    "Medical Necessity": 0.999457,
    "Experimental/Investigational": 0.000229,
    "Formulary Exception": 0.0,
    "Urgent Care": 0.000314
  }
}
```

Both predictions match the held-out labels for this record. The probabilities
are model outputs, not calibrated guarantees of correctness.

## TF-IDF baseline

The TF-IDF baseline uses only `state` text from `train.jsonl`. It fits a separate
linear classifier for each question and never reads development or test labels
during fitting.

The reproducible baseline script is:

```bash
.venv/bin/python scripts/eval_tfidf.py \
  --train data/imr-appeals/jsonl/train.jsonl \
  --data data/imr-appeals/jsonl \
  --split test \
  --out runs/tfidf/eval-test.json
```

The saved historical comparison artifact used below is
`runs/tfidf-test.json`, which records a word unigram/bigram TF-IDF representation
with a 100,000-feature cap and logistic regression (`C=4.0`). The later fast
recreation in `runs/tfidf/eval-test.json` uses SGD logistic loss and is a slightly
different baseline; its result should not be mixed with the historical number.

## Test-set results

All results below use the same 9,723-record untouched test set.

### Main finding: fine-tuning provides the large gain

Fine-tuning raises overall accuracy from **63.38% for the untuned base probe to
85.45% for InsureJev**, a gain of **22.07 percentage points**. The largest
improvement is on `decision`: 46.64% to 77.20%. This is the primary comparison
for InsureJev.

| System | Overall accuracy | Appeal type | Decision | Majority baseline |
|---|---:|---:|---:|---:|
| InsureJev `step-7500` | **85.45%** | **93.71%** | **77.20%** | 66.07% |
| Untuned Qwen base probe | 63.38% | 80.11% | 46.64% | 66.07% |
| TF-IDF + logistic regression (side baseline) | 83.63% | 92.09% | 75.16% | 66.07% |

InsureJev improves over the saved TF-IDF baseline by:

- **1.82 percentage points overall**
- **1.62 points on `appeal_type`**
- **2.04 points on `decision`**

The TF-IDF model is included as a useful non-neural reference point. InsureJev
is 1.82 percentage points better overall than that saved TF-IDF baseline, but
the base-probe comparison above is the key measure of the gain from adapting the
generative model.

Probability metrics from the InsureJev and base-probe reports are:

| System | Brier score |
|---|---:|
| InsureJev `step-7500` | 0.2012 |
| Untuned Qwen base probe | 0.5268 |

Lower Brier is better. The saved TF-IDF comparison artifact reports accuracy,
macro-F1, and ECE but does not contain a Brier score, so it is omitted from that
part of the comparison.

## Result files

- [InsureJev test report](results/insurejev-step-7500-eval-test.json)
- [Untuned base-probe report](results/base-probe-0.8b-test.json)
- [Saved TF-IDF comparison](results/tfidf-test.json)
- [Recorded training configuration](results/insurejev-training-config.json)

The base model weights are not included in the InsureJev checkpoint. They are
loaded separately from Qwen3.5-0.8B-Base.

## Acknowledgements

InsureJev builds on the decision-model architecture and implementation patterns
from [KEV](https://github.com/jaredpalmer/kev), including its LoRA and pointer
head approach, and on the adapted implementation in the
[`medjev/` package](https://github.com/JunMa11/MedJev/tree/main/medjev) from
[MedJev](https://github.com/JunMa11/MedJev). These projects provided the main
upstream design and code lineage for the training, evaluation, and serving
workflow used here. Please retain the upstream license and attribution notices
when redistributing derivative code.

The base model is [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)
by Alibaba Cloud. The appeal records are provided by the
[Persius/imr-appeals dataset](https://huggingface.co/datasets/Persius/imr-appeals).
