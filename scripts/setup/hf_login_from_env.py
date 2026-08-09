#!/usr/bin/env python3
"""Non-interactive Hugging Face login using HF_TOKEN from .env."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def main() -> int:
    load_dotenv(ROOT / ".env")
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("ERROR: HF_TOKEN is empty in .env", file=sys.stderr)
        print("  1. Get token: https://huggingface.co/settings/tokens", file=sys.stderr)
        print("  2. Accept licenses on any gated model pages you need", file=sys.stderr)
        print("  3. Set HF_TOKEN=hf_... in .env", file=sys.stderr)
        return 1

    from huggingface_hub import login, whoami

    login(token=token, add_to_git_credential=False)
    info = whoami()
    print("OK: logged in as", info.get("name") or info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
