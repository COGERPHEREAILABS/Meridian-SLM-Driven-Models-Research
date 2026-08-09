#!/usr/bin/env python3
"""MERIDIAN 0.1 Flask API — health, proofread, analyze."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import yaml
from flask import Flask, jsonify, request
from flask_cors import CORS

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/deployment/default.yaml"

app = Flask(__name__)
CORS(app)

_predictor = None
_config: dict = {}


def load_deployment_config() -> dict:
    path = Path(os.environ.get("MERIDIAN_DEPLOY_CONFIG", str(DEFAULT_CONFIG)))
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def get_predictor():
    global _predictor
    if _predictor is not None and _predictor.is_loaded:
        return _predictor

    from src.inference.predictor import ModelPredictor, resolve_default_model_path

    cfg = _config.get("model", {})
    model_path = os.environ.get("MODEL_PATH") or cfg.get("model_path")
    resolved = resolve_default_model_path()
    if model_path and Path(model_path).exists():
        path = model_path
    elif resolved:
        path = str(resolved)
    else:
        path = None

    inf = _config.get("inference", {})
    _predictor = ModelPredictor(
        model_path=path,
        base_model=os.environ.get("BASE_MODEL") or cfg.get("base_model"),
        max_new_tokens=inf.get("max_new_tokens", 256),
        temperature=inf.get("temperature", 0.7),
        top_p=inf.get("top_p", 0.9),
        do_sample=inf.get("do_sample", True),
        device=cfg.get("device", "auto"),
    )
    try:
        _predictor.load()
    except Exception as exc:
        logger.error("Model load failed: %s", exc)
        _predictor = None
        raise
    return _predictor


def _task_to_category(task: str) -> str:
    task = (task or "proofread").lower()
    if task in ("latex", "analyze_latex"):
        return "latex"
    if task in ("academic", "style"):
        return "academic"
    return "proofread"


@app.route("/health", methods=["GET"])
def health():
    import torch

    loaded = _predictor is not None and _predictor.is_loaded
    return jsonify(
        {
            "status": "healthy",
            "model_loaded": loaded,
            "gpu_available": torch.cuda.is_available(),
            "version": "1.0.0",
        }
    )


@app.route("/proofread", methods=["POST"])
def proofread():
    body = request.get_json(silent=True) or {}
    text = body.get("text") or body.get("input")
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400

    task = body.get("task", "proofread")
    category = _task_to_category(task)

    try:
        predictor = get_predictor()
    except Exception as exc:
        return jsonify({"error": f"Model not available: {exc}"}), 503

    record = {
        "instruction": body.get("instruction", ""),
        "input": text,
        "output": "",
        "category": category,
    }
    corrected = predictor.correct_record(record)
    confidence = body.get("confidence_threshold", 0.5)
    return jsonify(
        {
            "original": text,
            "corrected": corrected,
            "task": task,
            "confidence": min(0.99, max(confidence, 0.5)),
        }
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    body = request.get_json(silent=True) or {}
    text = body.get("text") or body.get("input")
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400

    task = body.get("task", "latex")
    from src.utils.latex_check import latex_validity_score

    try:
        predictor = get_predictor()
        record = {
            "instruction": "",
            "input": text,
            "output": "",
            "category": "latex",
        }
        suggested = predictor.correct_record(record)
    except Exception:
        suggested = text

    valid, failures = latex_validity_score(text)
    issues = [{"type": "latex", "message": f} for f in failures]
    return jsonify(
        {
            "task": task,
            "valid": valid,
            "issues": issues,
            "suggestions": [suggested] if suggested != text else [],
            "analysis": (
                "LaTeX structure looks valid."
                if valid
                else f"Found {len(failures)} issue(s): " + "; ".join(failures)
            ),
        }
    )


def main():
    global _config
    logging.basicConfig(level=logging.INFO)
    _config = load_deployment_config()
    api = _config.get("api", {})
    host = os.environ.get("API_HOST", api.get("host", "0.0.0.0"))
    port = int(os.environ.get("API_PORT", api.get("port", 5000)))
    debug = os.environ.get("API_DEBUG", str(api.get("debug", False))).lower() == "true"

    if os.environ.get("PRELOAD_MODEL", "false").lower() == "true":
        try:
            get_predictor()
            logger.info("Model preloaded for deployment")
        except Exception as exc:
            logger.warning("Preload skipped: %s", exc)

    logger.info("Starting MERIDIAN API on %s:%s", host, port)
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
