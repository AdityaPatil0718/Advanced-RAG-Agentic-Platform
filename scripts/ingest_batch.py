#!/usr/bin/env python3
"""Batch ingest PDFs from a directory."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_state import get_pipeline
from src.monitoring.logger import logger


async def main():
    parser = argparse.ArgumentParser(description="Batch ingest PDFs")
    parser.add_argument("input", help="Directory or PDF file to ingest")
    parser.add_argument("--glob", default="*.pdf", help="Glob pattern (default: *.pdf)")
    args = parser.parse_args()

    path = Path(args.input)
    if path.is_file():
        paths = [str(path)]
    else:
        paths = [str(p) for p in path.glob(args.glob)]

    if not paths:
        logger.warning("No PDFs found in", path=str(path))
        return

    logger.info(f"Ingesting {len(paths)} PDFs from", path=str(path))
    pipeline = get_pipeline()
    results = await pipeline.ingest_pdfs(paths)

    success = sum(1 for r in results if r.status == "success")
    failed = sum(1 for r in results if r.status == "error")
    logger.info(
        f"Ingestion complete",
        total=len(results),
        success=success,
        failed=failed,
    )

    for r in results:
        status_icon = "✅" if r.status == "success" else "❌"
        print(f"  {status_icon} {r.filename}: {r.pages}p, {r.chunks} chunks, {r.total_tokens} tokens")


if __name__ == "__main__":
    asyncio.run(main())
