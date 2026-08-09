"""MERIDIAN 0.1 — Gemma fine-tuning for academic proofreading and LaTeX repair."""

__version__ = "1.0.0"

__all__ = [
    "DataLoader",
    "load_model",
    "Trainer",
    "Evaluator",
]

_LAZY_IMPORTS = {
    "DataLoader": ("src.data.loader", "DataLoader"),
    "load_model": ("src.models.model", "load_model"),
    "Trainer": ("src.training.trainer", "Trainer"),
    "Evaluator": ("src.evaluation.evaluator", "Evaluator"),
}


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr = _LAZY_IMPORTS[name]
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, attr)
