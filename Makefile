.PHONY: install install-dev test lint format clean data train-cpu-dev eval-baseline eval-cpu-dev verify
.PHONY: researchbench-data researchbench-verify train-researchbench-gpu export-researchbench-gguf

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt

test:
	PYTHONPATH=. pytest tests/

lint:
	black --check src/ tests/
	isort --check-only src/ tests/
	flake8 src/ tests/
	mypy src/ --ignore-missing-imports

format:
	black src/ tests/
	isort src/ tests/

install-hooks:
	pre-commit install

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf .coverage htmlcov/ dist/ build/ *.egg-info

data:
	PYTHONPATH=. python scripts/data_collection/download_data.py

train-cpu-dev:
	PYTHONPATH=. python scripts/training/train.py --cpu-dev

eval-baseline:
	PYTHONPATH=. python scripts/evaluation/run_experiment.py baseline --num-samples 5

eval-cpu-dev:
	PYTHONPATH=. python scripts/evaluation/run_experiment.py cpu_dev --num-samples 5

verify:
	PYTHONPATH=. python scripts/setup/verify_project.py

researchbench-data:
	PYTHONPATH=. python scripts/data_collection/build_researchbench_sft.py
	PYTHONPATH=. python scripts/data_collection/process_researchbench.py

researchbench-verify:
	PYTHONPATH=. venv/bin/python scripts/setup/verify_researchbench_gpu.py

train-researchbench-gpu:
	bash scripts/training/train_researchbench_gpu.sh

export-researchbench-gguf:
	PYTHONPATH=. venv/bin/python scripts/training/export_researchbench_gguf.py
