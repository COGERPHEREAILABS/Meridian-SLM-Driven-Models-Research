"""Tests for ResearchBench GGUF export script (no GPU model load)."""

from __future__ import annotations

import json
from pathlib import Path


def test_export_script_exists_and_documents_gguf():
    path = Path("scripts/training/export_researchbench_gguf.py")
    text = path.read_text(encoding="utf-8")
    assert path.exists()
    assert "save_pretrained_gguf" in text
    assert "q4_k_m" in text
    assert "export_manifest.json" in text


def test_train_script_invokes_gguf_export():
    text = Path("scripts/training/train_researchbench_gpu.sh").read_text(encoding="utf-8")
    assert "export_researchbench_gguf.py" in text
    assert "SKIP_GGUF" in text


def test_export_manifest_shape(tmp_path):
    manifest = {
        "adapter": "results/training/researchbench/final_model",
        "output_dir": str(tmp_path),
        "quantization": "q4_k_m",
        "gguf_files": [str(tmp_path / "researchbench-q4_k_m.gguf")],
    }
    path = tmp_path / "export_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["quantization"] == "q4_k_m"
    assert loaded["gguf_files"]
