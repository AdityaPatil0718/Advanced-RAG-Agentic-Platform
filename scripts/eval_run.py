#!/usr/bin/env python3
"""Evaluate the indexed documents from the command line.

Retrieval benchmark (Precision@K / Recall@K per strategy, MMS shown as N/A until defined):
    python scripts/eval_run.py retrieval dataset.json --ks 1 3 5 10 [--faiss-indexes]

Answer-quality evaluation of live answers (faithfulness, hallucination rate, relevance,
correctness, citation correctness):
    python scripts/eval_run.py answers cases.json

Dataset format (retrieval) - labels can be chunk ids, documents, pages or substrings:
    {"name": "demo", "queries": [{"question": "...", "relevant_substrings": ["..."]}]}
Cases format (answers): [{"question": "...", "reference_answer": "optional"}]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_state import get_pipeline
from src.core.models import QueryRequest
from src.evaluation.retrieval_evaluator import EvalDataset, preset_strategies


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


async def run_retrieval(args: argparse.Namespace) -> None:
    pipeline = get_pipeline()
    dataset = EvalDataset.load(Path(args.dataset))
    strategies = preset_strategies(pipeline.config.retrieval, pipeline.config.vector_store)
    if not args.faiss_indexes:
        strategies = [s for s in strategies if s.faiss_index is None]
    run = await pipeline.retrieval_evaluator().evaluate(dataset, strategies, tuple(args.ks))
    for w in run.warnings:
        print(f"warning: {w}")
    header = ["strategy", *[f"P@{k}" for k in run.ks], *[f"R@{k}" for k in run.ks], "MMS", "ms"]
    print("\t".join(header))
    for r in run.results:
        row = [r.name, *[_fmt(r.precision.get(k)) for k in run.ks],
               *[_fmt(r.recall.get(k)) for k in run.ks], _fmt(r.mms.score), f"{r.mean_latency_ms:.0f}"]
        print("\t".join(row))
        if r.index_note:
            print(f"  note: {r.index_note}")
    if args.output:
        Path(args.output).write_text(run.model_dump_json(indent=2), "utf-8")
        print(f"saved {args.output}")


async def run_answers(args: argparse.Namespace) -> None:
    pipeline = get_pipeline()
    cases = json.loads(Path(args.cases).read_text("utf-8"))
    out = []
    for case in cases:
        resp = await pipeline.aquery(QueryRequest(query=case["question"]))
        ev = await pipeline.evaluate_answer(resp, case["question"], case.get("reference_answer"))
        print(f"\nQ: {case['question']}")
        for m in ev.metrics():
            print(f"  {m.metric:<22} {_fmt(m.score):>6}  [{m.status.value}]  {m.explanation[:100]}")
        out.append(ev.model_dump(mode="json"))
    if args.output:
        Path(args.output).write_text(json.dumps(out, indent=2), "utf-8")
        print(f"saved {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG system")
    sub = parser.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("retrieval", help="Benchmark retrieval strategies")
    r.add_argument("dataset")
    r.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10])
    r.add_argument("--faiss-indexes", action="store_true", help="also compare FAISS Flat/IVF/HNSW")
    r.add_argument("--output")
    a = sub.add_parser("answers", help="Evaluate generated answers")
    a.add_argument("cases")
    a.add_argument("--output")
    args = parser.parse_args()
    asyncio.run(run_retrieval(args) if args.mode == "retrieval" else run_answers(args))


if __name__ == "__main__":
    main()
