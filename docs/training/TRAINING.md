# Training Pipeline

Fine-tune Gemma 2 with LoRA (Unsloth + TRL) on processed JSONL data.

## Google Colab (no local GPU)

Use the notebook when your laptop has no NVIDIA GPU:

1. **Zip data on laptop:**
   ```bash
   cd MERIDIAN0.1_Model
   bash scripts/training/prepare_colab_data.sh
   ```
2. Open **`notebooks/MERIDIAN_E1_Colab_Unsloth.ipynb`** in [Google Colab](https://colab.research.google.com/) (upload the file or open from Drive).
3. **Runtime → T4 GPU** → run all cells.
4. **Hugging Face login** — accept [Gemma-2-2b](https://huggingface.co/google/gemma-2-2b), create a **Read** token at [settings/tokens](https://huggingface.co/settings/tokens). In the notebook login cell, keep `USE_COLAB_SECRET = False` and paste `hf_...` when prompted.
   - If you see **`401 Unauthorized`** or **`Colab vault is invalid`**: Colab **Secrets** still has an old `HF_TOKEN`. Delete it → **Runtime → Restart session** → re-run the login cell (or update the secret with a fresh token).
5. Upload `meridian_colab_data.zip` when the notebook asks.
6. After training, download `meridian_final_model.zip` and unzip to:
   ```
   MERIDIAN0.1_Model/results/training/final_model/
   ```

Uses **Unsloth** + `unsloth/gemma-2-2b` (4-bit), same LoRA settings as `configs/training/default.yaml`.

---

## Prerequisites (local GPU)

1. **Processed data** — run the [data pipeline](../data/PIPELINE.md) first:
   - `data/processed/train.jsonl`
   - `data/processed/val.jsonl` (optional but recommended)

2. **GPU** — CUDA recommended; 4-bit loading enabled by default.

3. **Hugging Face** — accept Gemma license and login:
   ```bash
   huggingface-cli login
   ```

4. **Install deps**:
   ```bash
   pip install -r requirements.txt
   ```

## Run training

```bash
# Default config
PYTHONPATH=. python scripts/training/train.py

# Custom config
PYTHONPATH=. python scripts/training/train.py --config configs/training/default.yaml

# With Weights & Biases
PYTHONPATH=. python scripts/training/train.py --use-wandb
```

## Config (`configs/training/default.yaml`)

| Section | Key fields |
|---------|------------|
| `model` | `name`, `max_seq_length`, `load_in_4bit` |
| `lora` | `r`, `lora_alpha`, `target_modules` |
| `training` | epochs, batch size, LR, `output_dir` |
| `data` | paths to train/val JSONL, `max_samples` |

## Outputs

```
results/training/
├── checkpoint-*/
├── final_model/      # LoRA weights + tokenizer
└── (wandb logs if enabled)
```

Copy `final_model/` to `models/final/` for deployment.

## Modules

| File | Role |
|------|------|
| `src/data/dataset.py` | JSONL → HF Dataset with chat-formatted `text` |
| `src/training/trainer.py` | Model load, LoRA, SFTTrainer loop |
| `scripts/training/train.py` | CLI entrypoint |

## Smoke test (CPU, tiny sample)

Set in config or override `data.max_samples: 4` and use a small public model only if Gemma access is unavailable.
