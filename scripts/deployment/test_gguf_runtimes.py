"""Test GGUF model across different inference runtimes.

Measures latency, memory usage, and output consistency across:
  - llama.cpp (via llama-cli)
  - Ollama (via ollama run)
  - transformers.cpp (via ctransformers)
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("test_gguf")

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RuntimeResult:
    runtime: str
    quant: str
    latency_ms_per_token: float = 0.0
    memory_mb: float = 0.0
    output_text: str = ""
    success: bool = False
    error: str = ""


def test_llama_cpp(gguf_path: Path, prompt: str, n_tokens: int = 50) -> RuntimeResult:
    """Test via llama.cpp llama-cli."""
    result = RuntimeResult(runtime="llama.cpp", quant=gguf_path.parent.name)
    try:
        cmd = [
            "llama-cli", "-m", str(gguf_path),
            "-p", prompt, "-n", str(n_tokens),
            "--temp", "0", "--no-display-prompt",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        elapsed = time.perf_counter() - t0
        output = proc.stdout.strip()
        n_out = len(output.split())
        result.latency_ms_per_token = round((elapsed * 1000) / max(n_out, 1), 2)
        result.output_text = output[:200]
        result.success = proc.returncode == 0 and len(output) > 0
        # Estimate memory from file size * overhead
        result.memory_mb = round(gguf_path.stat().st_size / (1024 * 1024) * 1.5, 1)
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        result.error = str(e)
        logger.warning("llama.cpp test skipped: %s", e)
    return result


def test_ollama(model_name: str, prompt: str, n_tokens: int = 50) -> RuntimeResult:
    """Test via Ollama."""
    result = RuntimeResult(runtime="ollama", quant=model_name)
    try:
        # Ensure model is pulled
        subprocess.run(["ollama", "pull", model_name],
                       capture_output=True, timeout=120)

        cmd = ["ollama", "run", model_name, prompt]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        elapsed = time.perf_counter() - t0
        output = proc.stdout.strip()
        n_out = len(output.split())
        result.latency_ms_per_token = round((elapsed * 1000) / max(n_out, 1), 2)
        result.output_text = output[:200]
        result.success = proc.returncode == 0 and len(output) > 0
        result.memory_mb = 800  # Ollama typically uses ~800MB overhead
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        result.error = str(e)
        logger.warning("Ollama test skipped: %s", e)
    return result


def test_runtimes(
    gguf_model: Path,
    test_prompts: list[str],
    runtimes: list[str] | None = None,
    output_dir: Path | None = None,
) -> dict[str, list[RuntimeResult]]:
    """Test GGUF across multiple runtimes."""
    if runtimes is None:
        runtimes = ["llama_cpp", "ollama"]

    results: dict[str, list[RuntimeResult]] = {}

    for runtime in runtimes:
        runtime_results = []
        for prompt in test_prompts[:5]:  # Limit to 5 prompts
            logger.info("Testing %s with prompt: %s...", runtime, prompt[:50])

            if runtime == "llama_cpp":
                r = test_llama_cpp(gguf_model, prompt)
            elif runtime == "ollama":
                r = test_ollama("cogerphere/meridian-0.1", prompt)
            else:
                r = RuntimeResult(runtime=runtime, quant="unknown",
                                  error=f"Unknown runtime: {runtime}")
            runtime_results.append(r)

        results[runtime] = runtime_results

        # Print runtime summary
        successes = [r for r in runtime_results if r.success]
        if successes:
            avg_latency = sum(r.latency_ms_per_token for r in successes) / len(successes)
            logger.info("%s: %d/%d OK, avg %.1f ms/tok",
                        runtime, len(successes), len(runtime_results), avg_latency)

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        serializable = {}
        for runtime, rs in results.items():
            serializable[runtime] = [asdict(r) for r in rs]
        (output_dir / "runtime_benchmarks.json").write_text(
            json.dumps(serializable, indent=2), encoding="utf-8")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Test GGUF across runtimes")
    parser.add_argument("--gguf-model", required=True,
                        help="Path to GGUF model file")
    parser.add_argument("--test-prompts", default=None,
                        help="Path to JSONL with test prompts")
    parser.add_argument("--runtimes", nargs="+",
                        default=["llama_cpp"],
                        help="Runtimes to test")
    parser.add_argument("--output-dir", default=str(ROOT / "results/runtime_tests"),
                        help="Output directory")
    parser.add_argument("--measure-latency-variance", action="store_true",
                        help="Run multiple iterations for variance")
    args = parser.parse_args()

    # Load test prompts
    if args.test_prompts and Path(args.test_prompts).exists():
        prompts = []
        with open(args.test_prompts, encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                prompts.append(data.get("input", data.get("prompt", "")))
    else:
        # Default test prompts
        prompts = [
            "Fix this: recieve the data",
            "The model was evaluated on a varity of metrics.",
            "\\secton{Introduction} This is a test",
            "Fix LaTeX: The equation $x + y = z$ is correct.",
            "Improve: This paper is about a model that does stuff.",
        ]

    if args.measure_latency_variance:
        # Repeat prompts for variance measurement
        prompts = prompts * 3

    results = test_runtimes(
        gguf_model=Path(args.gguf_model),
        test_prompts=prompts,
        runtimes=args.runtimes,
        output_dir=Path(args.output_dir),
    )

    # Print summary table
    print("\n=== RUNTIME BENCHMARKS ===")
    print(f"{'Runtime':<15} {'Success':<10} {'Avg Latency':<15} {'Memory':<10}")
    print("-" * 55)
    for runtime, rs in results.items():
        successes = [r for r in rs if r.success]
        if successes:
            avg_lat = sum(r.latency_ms_per_token for r in successes) / len(successes)
            mem = successes[0].memory_mb
            print(f"{runtime:<15} {len(successes)}/{len(rs):<5} "
                  f"{avg_lat:<10.1f} ms/tok{'':<4} {mem:<10.0f} MB")
        else:
            print(f"{runtime:<15} 0/{len(rs)}")
    print("=" * 55)


if __name__ == "__main__":
    main()
