#!/usr/bin/env python3
"""List the Gemini models your API key can use, and check the ones configured in .env.

    python scripts/list_models.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import google.generativeai as genai  # noqa: E402

from src.config.settings import settings  # noqa: E402


def main() -> int:
    if not settings.GEMINI_API_KEY:
        print("GEMINI_API_KEY is not set (put it in .env).")
        return 1
    genai.configure(api_key=settings.GEMINI_API_KEY)
    gen, emb = set(), set()
    for m in genai.list_models():
        name = m.name.removeprefix("models/")
        if "generateContent" in m.supported_generation_methods:
            gen.add(name)
        if "embedContent" in m.supported_generation_methods:
            emb.add(name)
    print("Text/vision generation models:\n  " + "\n  ".join(sorted(gen)))
    print("\nEmbedding models:\n  " + "\n  ".join(sorted(emb)))
    print()
    ok = True
    for label, value, pool in [
        ("LLM_MODEL", settings.LLM_MODEL, gen), ("VISION_MODEL", settings.VISION_MODEL, gen),
        ("RERANKING_MODEL", settings.RERANKING_MODEL, gen),
        ("EMBEDDING_MODEL", settings.EMBEDDING_MODEL, emb),
    ]:
        found = value.removeprefix("models/") in pool
        ok &= found
        print(f"{'OK     ' if found else 'MISSING'} {label}={value}")
    if not ok:
        print("\nSet the MISSING ones in .env to a model from the lists above.")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
