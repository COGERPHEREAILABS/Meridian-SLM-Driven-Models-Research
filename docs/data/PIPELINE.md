# Data Pipeline

Concise reference for MERIDIAN 0.1 data collection and processing.

## Layout


| Path                         | Purpose                                        |
| ---------------------------- | ---------------------------------------------- |
| `data/raw/*.jsonl`           | Collected sources (gitignored except examples) |
| `data/processed/train.jsonl` | Training split                                 |
| `data/processed/val.jsonl`   | Validation split                               |
| `data/processed/test.jsonl`  | Test split                                     |
| `data/processed/stats.json`  | Row counts after processing                    |


## Record format

Each JSONL line:

```json
{
  "instruction": "Task description",
  "input": "Flawed or draft text",
  "output": "Corrected text",
  "category": "proofread|latex|academic|manual",
  "source": "arxiv|manual|synthetic"
}
```

## Steps (in order)

### 1. Manual curation (highest quality)

Copy `data/raw/manual.csv.example` → `data/raw/manual.csv`, fill rows, then:

```bash
python scripts/data_collection/prepare_manual_data.py \
  --input data/raw/manual.csv \
  --output data/raw/manual.jsonl
```

### 2. arXiv collection

Fetches abstracts; builds pairs by degrading clean abstract → `input`.

```bash
python scripts/data_collection/arxiv_collector.py \
  --output data/raw/arxiv.jsonl \
  --count 100 \
  --category cs.AI
```

Respects arXiv rate limits (`--delay 3` default).

### 3. Synthetic augmentation

Copy `good_samples.jsonl.example` → `good_samples.jsonl`, add clean examples, then:

```bash
python scripts/data_collection/generate_synthetic.py \
  --input data/raw/good_samples.jsonl \
  --output data/raw/synthetic.jsonl \
  --multiplier 3
```

### 4. Merge and split

```bash
python scripts/data_collection/process_dataset.py --config configs/data/default.yaml
```

Or run all enabled steps:

```bash
python scripts/data_collection/run_pipeline.py --config configs/data/default.yaml
```

Use `--skip-arxiv` for offline runs; `--arxiv-count 50` to limit fetch size.

## Modules


| Module                     | Role                                      |
| -------------------------- | ----------------------------------------- |
| `src/data/augmentation.py` | Spelling, grammar, LaTeX error injection  |
| `src/data/processor.py`    | Merge, validate, dedupe, stratified split |
| `src/data/loader.py`       | JSONL I/O and validation                  |


## Config

`configs/data/default.yaml` — enable/disable sources, split ratios, length limits.