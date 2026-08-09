# MERIDIAN — SLM-Driven Models Research

Research repository for **MERIDIAN 0.1**: LoRA fine-tuning of SmolLM2-135M and Qwen3-0.6B (Meridian-AC-Nano) on literature, LaTeX, and academic thesis proofreading.

**Repository:** [github.com/COGERPHEREAILABS/Meridian-SLM-Driven-Models-Research](https://github.com/COGERPHEREAILABS/Meridian-SLM-Driven-Models-Research)
**DOI:** [10.5281/zenodo.21863555](https://doi.org/10.5281/zenodo.21863555)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 Table of Contents

- [Quick Start](#quick-start)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Deployment](#deployment)
- [Results](#results)
- [Contributing](#contributing)
- [License](#license)

## Quick Start

```bash
# Clone and setup
git clone git@github.com:COGERPHEREAILABS/Meridian-SLM-Driven-Models-Research.git
cd Meridian-SLM-Driven-Models-Research
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Download / build data (first time, offline-friendly)
PYTHONPATH=. python scripts/data_collection/download_data.py

# Train model
python scripts/training/train.py --config configs/training/default.yaml

# Evaluate (after generating predictions)
PYTHONPATH=. python scripts/evaluation/run_experiment.py main --num-samples 50
```

## 🎯 Features

- ✅ **Budget-Friendly**: Free Colab, $2-3 Vast.ai, or your local GPU
- ✅ **Production-Ready**: Full pipeline from data to deployment
- ✅ **Well-Documented**: Comprehensive docs and research documentation
- ✅ **Modular Design**: Reusable components for data, training, evaluation
- ✅ **MLOps Best Practices**: Logging, versioning, reproducibility
- ✅ **Extensible**: Easy to adapt for other models/tasks
- ✅ **Industry Standard**: CI/CD, testing, documentation

## 📊 Architecture

```
Data Collection → Data Processing → Training → Evaluation → Deployment
      ↓               ↓                ↓          ↓            ↓
  arXiv/Manual    Cleaning/Balance   LoRA     Metrics/Tests  Flask API
  Synthetic       Train/Val/Test     Unsloth  ROUGE/BLEU    Docker
```

## 💾 Installation

### Prerequisites
- Python 3.10+
- CUDA 11.8+ (for GPU training)
- 16GB+ RAM (8GB minimum with optimization)
- 500GB+ disk space (for models and data)

### Environment Setup

```bash
# Clone repository
git clone git@github.com:COGERPHEREAILABS/Meridian-SLM-Driven-Models-Research.git
cd Meridian-SLM-Driven-Models-Research

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# (Optional) Install development dependencies
pip install -r requirements-dev.txt
```

### Verify Installation

```bash
python -c "import torch; print(torch.cuda.is_available())"
python -c "from unsloth import FastLanguageModel; print('✓ Unsloth ready')"
```

## 📊 Data Preparation

### Data Sources

The project collects data from multiple sources:

1. **arXiv** (800-1,200 pairs)
   - Academic papers abstracts
   - Used for academic writing improvement

2. **Manual Curation** (300-500 pairs)
   - Your own thesis/papers
   - High-quality, domain-specific

3. **Synthetic Generation** (1,500-2,000 pairs)
   - Generated error variants
   - Grammar, LaTeX, spelling corrections

### Data Collection

See **[docs/data/PIPELINE.md](docs/data/PIPELINE.md)** for step-by-step details.

```bash
# Download arXiv papers
python scripts/data_collection/arxiv_collector.py \
    --output data/raw/arxiv.jsonl \
    --count 500 \
    --category cs.AI

# Prepare local data
python scripts/data_collection/prepare_manual_data.py \
    --input data/raw/manual.csv \
    --output data/raw/manual.jsonl

# Generate synthetic data
python scripts/data_collection/generate_synthetic.py \
    --input data/raw/good_samples.jsonl \
    --output data/raw/synthetic.jsonl \
    --multiplier 3

# Process all data
python scripts/data_collection/process_dataset.py \
    --input-dir data/raw \
    --output-dir data/processed \
    --train-split 0.8 \
    --val-split 0.1 \
    --test-split 0.1
```

**Output Format (JSONL)**
```json
{
  "instruction": "Fix LaTeX syntax errors",
  "input": "\\section{Introdction}\n$x^2 + y2$",
  "output": "\\section{Introduction}\n$x^2 + y^2$",
  "category": "latex"
}
```

## 🔥 Training

See **[docs/training/TRAINING.md](docs/training/TRAINING.md)** for prerequisites and outputs.

### Configuration-Based Training

All training uses YAML configuration files for reproducibility:

```bash
# Default training
python scripts/training/train.py

# Custom configuration
python scripts/training/train.py --config configs/training/custom.yaml

# With Weights & Biases logging
python scripts/training/train.py --config configs/training/default.yaml --use-wandb
```

### Configuration Structure

```yaml
# configs/training/default.yaml
model:
  name: "HuggingFaceTB/SmolLM2-135M-Instruct"
  max_seq_length: 768

training:
  output_dir: "./results/training"
  num_epochs: 3
  batch_size: 4
  learning_rate: 2e-4
  warmup_steps: 100

lora:
  r: 16
  lora_alpha: 32
  target_modules: ["q_proj", "v_proj"]
  lora_dropout: 0.05

data:
  train_file: "data/processed/train.jsonl"
  val_file: "data/processed/val.jsonl"
  max_samples: null  # null = use all
```

### Training Outputs

```
results/training/
├── checkpoint-500/
├── checkpoint-1000/
├── final_model/
├── training_state.json
└── logs.jsonl
```

## 📈 Evaluation

### Automatic Evaluation

```bash
# Generate predictions, then score metrics
PYTHONPATH=. python scripts/evaluation/generate.py \
    --test-file data/processed/test.jsonl \
    --output results/evaluation/predictions.jsonl

PYTHONPATH=. python scripts/evaluation/evaluate.py \
    --test-file data/processed/test.jsonl \
    --predictions results/evaluation/predictions.jsonl \
    --output-dir results/evaluation

# Or run a named experiment (baseline, cpu_dev, main, holdout)
PYTHONPATH=. python scripts/evaluation/run_experiment.py main --num-samples 50
```

### Metrics Computed

- **ROUGE-1, ROUGE-L**: Unigram and longest common subsequence
- **BLEU-4**: Precision of 4-grams
- **LaTeX Validity**: Brace matching and syntax checks
- **Exact Match**: Perfect match with reference
- **Inference Speed**: Tokens per second
- **Generation Quality**: Sample outputs analysis

### Results Format

```json
{
  "rouge": {
    "rouge1": 0.68,
    "rougeL": 0.62
  },
  "bleu": 0.38,
  "latex_validity": 0.96,
  "exact_match": 0.15,
  "inference_speed_tps": 52.3,
  "samples": [
    {
      "input": "...",
      "expected": "...",
      "generated": "...",
      "rouge1": 0.65,
      "exact_match": false
    }
  ]
}
```

## 🚀 Deployment

### Download Pre-trained Models (GGUF)

Pre-trained GGUF model weights are distributed as
[GitHub Release assets](https://github.com/COGERPHEREAILABS/Meridian-SLM-Driven-Models-Research/releases)
(larger than 100 MB, so not stored in the git tree). Download and place them locally:

```text
# Meridian 0.1 (SmolLM2-135M) — small, runs on any laptop
meridian-0.1.Q4_K_M.gguf   # 105 MB   (production default)
meridian-0.1.Q8_0.gguf     # 145 MB   (reference)

# Meridian-AC-Nano (Qwen3-0.6B) — most accurate, ROUGE-L 0.929
meridian-nano.Q4_K_M.gguf  # 378 MB   (best size/speed)
meridian-nano.Q8_0.gguf    # 610 MB   (recommended, fully verified)
meridian-nano.F16.gguf     # 1142 MB  (max fidelity, fully verified)
```

### Ollama (recommended for local chat)

```text
# Meridian 0.1
ollama create meridian-0.1 -f models/meridian_0.1_gguf/Modelfile
ollama run meridian-0.1 "Fix this LaTeX: \secton{Intro} is broken."

# Meridian-AC-Nano (most capable)
cd models/meridian_nano_gguf_files
ollama create meridian-nano -f ../meridian_nano_gguf/Modelfile.F16
ollama run meridian-nano "Fix this LaTeX: \secton{Intro} is broken."
```

### Local Deployment

```bash
# Flask API
python scripts/deployment/app.py

# API will be available at http://localhost:5000

# Test endpoint
curl -X POST http://localhost:5000/proofread \
  -H "Content-Type: application/json" \
  -d '{"text": "The metodology are diferent"}'
```

### Docker Deployment

```bash
# Build image
docker build -t meridian0-1-api .

# Run container
docker run -p 5000:5000 meridian0-1-api

# Or use docker-compose
docker-compose up -d
```

### API Endpoints

**POST `/proofread`**
```bash
Request:
{
  "text": "The metodology are diferent",
  "task": "proofread"
}

Response:
{
  "original": "The metodology are diferent",
  "corrected": "The methodology is different",
  "task": "proofread",
  "confidence": 0.92
}
```

**POST `/analyze`**
```bash
Request:
{
  "text": "Complex LaTeX document...",
  "task": "latex"
}

Response:
{
  "analysis": "Detailed analysis of issues found",
  "errors": [
    {"type": "syntax", "location": 45, "suggestion": "..."}
  ]
}
```

**GET `/health`**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "gpu_available": true
}
```

## 📊 Results

### V1.0 Performance

| Metric | Target | Achieved |
|--------|--------|----------|
| ROUGE-L | >0.60 | 0.62 |
| LaTeX Validity | >90% | 95% |
| BLEU-4 | >0.30 | 0.38 |
| Inference Speed | >30 tok/s | 52.3 tok/s |
| Model Size | ~4GB | 4.2GB |
| Training Time | 4-20h | 6h (Vast.ai) |

### Research Insights

1. **Data Quality > Quantity**: Balanced 4,600 pairs beats 10,000 random ones
2. **LoRA Efficiency**: 8M parameters achieves 62% of 2B model improvement
3. **Synthetic Data Value**: 3x multiplier on good samples effective
4. **Inference Optimization**: Merged weights = 3.5x faster inference

## 📚 Documentation

- [Contributing Guide](CONTRIBUTING.md) — Setup, workflow, PR checklist
- [Metrics matrix](docs/research/METRICS_MATRIX.md)
- [Project overview (short)](docs/PROJECT_OVERVIEW.md)
- [Research notes & findings](docs/research/findings.md)
- [Architecture Guide](docs/architecture/design.md)
- [API Reference](docs/api/endpoints.md)
- [Deployment Guide](docs/deployment/setup.md)
- [Paper](paper/README.md) — LaTeX source, figures, and regenerable metrics macros

## 🔄 Version History

**v1.0** (Initial Release)
- Core fine-tuning pipeline
- Data collection from 3 sources
- Training on free/cheap GPUs
- Flask API deployment
- Comprehensive evaluation

**v1.1** (Planned)
- Feedback-based retraining
- +5% metric improvements
- Multi-model support
- Advanced APIs

## 🤝 Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

```bash
# Fork, create feature branch, commit, push, PR
git checkout -b feature/your-feature
git commit -am "Add your feature"
git push origin feature/your-feature
```

## 📜 License

MIT License - see [LICENSE](LICENSE) for details

## 🙏 Acknowledgments

- HuggingFace for SmolLM2, Qwen3; ModelScope for ungated base checkpoints
- Unsloth for optimization library
- HuggingFace for transformers
- Community contributions

## 📞 Support

- 📖 [Documentation](docs/)
- 💬 [Discussions](https://github.com/COGERPHEREAILABS/Meridian-SLM-Driven-Models-Research/discussions)
- 🐛 [Issues](https://github.com/COGERPHEREAILABS/Meridian-SLM-Driven-Models-Research/issues)

---

**Made with ❤️ for the ML community**

[⬆ Back to top](#)
