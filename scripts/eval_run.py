#!/usr/bin/env python3
"""Run evaluation on the RAG pipeline with a test dataset."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_state import get_pipeline
from src.evaluation.evaluator import Evaluator
from src.monitoring.logger import logger


async def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline")
    parser.add_argument("--queries", nargs="+", help="List of test queries")
    parser.add_argument("--ground-truths", nargs="+", help="Ground truth answers (optional)")
    parser.add_argument("--file", help="JSON file with test cases", default=None)
    args = parser.parse_args()

    test_cases = []

    if args.file:
        with open(args.file) as f:
            data = json.load(f)
        for item in data:
            test_cases.append((
                item.get("query", ""),
                item.get("ground_truth", ""),
            ))
    elif args.queries:
        ground_truths = args.ground_truths or [None] * len(args.queries)
        for q, gt in zip(args.queries, ground_truths):
            test_cases.append((q, gt))
    else:
        test_cases = [
            ("What is machine learning?", None),
            ("Explain deep learning", None),
            ("How does NLP work?", None),
        ]

    pipeline = get_pipeline()
    evaluator = Evaluator()

    queries = [q for q, _ in test_cases]
    gts = [gt for _, gt in test_cases]
    gt_list = [gt if gt else None for gt in gts]

    logger.info(f"Starting evaluation of {len(queries)} queries")
    results = await evaluator.evaluate_pipeline(pipeline, queries, gt_list)

    avg_faith = sum(r.faithfulness for r in results) / len(results)
    avg_rel = sum(r.answer_relevancy for r in results) / len(results)
    avg_prec = sum(r.context_precision for r in results) / len(results)
    avg_latency = sum(r.latency_ms for r in results) / len(results)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Faithfulness:    {avg_faith:.3f}")
    print(f"  Answer Relevancy: {avg_rel:.3f}")
    print(f"  Context Precision: {avg_prec:.3f}")
    print(f"  Avg Latency:     {avg_latency:.0f}ms")
    print("=" * 60)

    for r in results:
        print(f"\n  Q: {r.query[:60]}")
        print(f"     Faith={r.faithfulness:.2f}  Rel={r.answer_relevancy:.2f}  "
              f"Prec={r.context_precision:.2f}  {r.latency_ms:.0f}ms")

    output = Path("eval_results.json")
    output.write_text(
        json.dumps(
            {
                "metrics": {
                    "faithfulness": avg_faith,
                    "answer_relevancy": avg_rel,
                    "context_precision": avg_prec,
                    "avg_latency_ms": avg_latency,
                },
                "results": [
                    {
                        "query": r.query,
                        "faithfulness": r.faithfulness,
                        "answer_relevancy": r.answer_relevancy,
                        "context_precision": r.context_precision,
                        "latency_ms": r.latency_ms,
                    }
                    for r in results
                ],
            },
            indent=2,
        )
    )
    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    asyncio.run(main())
