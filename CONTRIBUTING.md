# Contributing to MERIDIAN 0.1

Thank you for contributing. This is a research repository — contributions that improve the reproducibility, correctness, or clarity of the pipeline, dataset, and paper are welcome.

## Getting started

1. Fork [Meridian-SLM-Driven-Models-Research](https://github.com/COGERPHEREAILABS/Meridian-SLM-Driven-Models-Research)
2. Clone your fork and set up the environment:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt
pre-commit install
```

## Development workflow

```bash
make format    # black + isort
make lint      # style checks + mypy
make test      # pytest with coverage
make verify    # check required artifacts exist
```

## Pre-commit hooks

This repo uses pre-commit hooks to enforce formatting, linting, typing, and secrets scanning automatically. Run `pre-commit install` after setup. CI runs the same checks.

## Pull request guidelines

- Keep changes focused and documented.
- Update tests when behavior changes.
- Do not commit secrets (`.env`, tokens, or model weights).
- Follow existing naming and module layout under `src/` and `scripts/`.

## Code of conduct

Be respectful and constructive in issues and reviews.
