from __future__ import annotations

import json

from fakes import FakeLLM

from src.core.models import Citation, MetricStatus, SourceType
from src.evaluation.answer_evaluator import AnswerEvaluator

EVIDENCE = "The Eiffel Tower is 330 metres tall and stands in Paris."
CITS = [Citation(id=1, source_type=SourceType.PDF, label="a.pdf, Page 1", source="a.pdf", page="1", text=EVIDENCE)]


def _llm(claims, verdicts, relevance=0.9, correctness=0.8, **extra):
    h = {
        "eval_claims": json.dumps({"claims": claims}),
        "eval_verify": json.dumps({"results": verdicts}),
        "eval_relevance": json.dumps({"score": relevance, "explanation": "direct"}),
        "eval_correct_ref": json.dumps({"score": correctness, "explanation": "ok", "missing": [], "incorrect": []}),
        "eval_correct_evid": json.dumps({"score": correctness, "explanation": "ok", "issues": []}),
    }
    h.update(extra)
    return FakeLLM(h)


def _claim(i, text, cited=(1,), inf=False):
    return {"id": i, "text": text, "cited": list(cited), "is_inference": inf}


async def _run(llm, answer="The tower is 330 metres tall [1]. It is made of gold [1].", cits=CITS, ref=None):
    return await AnswerEvaluator(llm).evaluate("How tall is it?", answer, cits, ref)


class TestFaithfulness:
    async def test_mixed_supported_and_unsupported(self):
        llm = _llm(
            [_claim(1, "The tower is 330 metres tall"), _claim(2, "It is made of gold")],
            [{"id": 1, "verdict": "supported", "supported_by": [1], "quote": "330 metres tall"},
             {"id": 2, "verdict": "unsupported", "supported_by": [], "quote": ""}])
        ev = await _run(llm)
        assert ev.faithfulness.status == MetricStatus.ESTIMATED and ev.faithfulness.score == 0.5
        assert ev.hallucination_rate.score == 0.5

    async def test_fabricated_quote_downgrades_support(self):
        llm = _llm([_claim(1, "The tower is 400 metres tall")],
                   [{"id": 1, "verdict": "supported", "supported_by": [1], "quote": "400 metres tall"}])
        ev = await _run(llm, answer="The tower is 400 metres tall [1].")
        assert ev.faithfulness.score == 0.0  # quote is not in the evidence

    async def test_contradicted_is_distinguished_from_unsupported(self):
        llm = _llm([_claim(1, "It is in London")],
                   [{"id": 1, "verdict": "contradicted", "supported_by": [], "quote": "stands in Paris"}])
        ev = await _run(llm, answer="It is in London [1].")
        assert ev.hallucination_rate.score == 1.0
        assert "contradict" in ev.hallucination_rate.explanation.lower()

    async def test_extraction_failure_is_na_not_a_score(self):
        ev = await _run(FakeLLM({"eval_claims": "garbage",
                                 "eval_relevance": json.dumps({"score": 1, "explanation": "x"}),
                                 "eval_correct_evid": json.dumps({"score": 1, "explanation": "x"})}))
        for m in (ev.faithfulness, ev.hallucination_rate):
            assert m.score is None and m.status != MetricStatus.OK

    async def test_no_evidence_is_na(self):
        llm = _llm([_claim(1, "Something")], [])
        ev = await _run(llm, answer="Something happened.", cits=[])
        assert ev.faithfulness.score is None and ev.faithfulness.status != MetricStatus.OK

    async def test_empty_answer_is_na(self):
        ev = await _run(_llm([], []), answer="  ")
        assert ev.faithfulness.score is None


class TestCitationCorrectness:
    async def test_nonexistent_citation_penalised(self):
        llm = _llm([_claim(1, "The tower is 330 metres tall", cited=(7,))],
                   [{"id": 1, "verdict": "supported", "supported_by": [1], "quote": "330 metres tall"}])
        ev = await _run(llm, answer="The tower is 330 metres tall [7].")
        assert ev.citation_correctness.score == 0.0

    async def test_correct_citation_scores_one(self):
        llm = _llm([_claim(1, "The tower is 330 metres tall")],
                   [{"id": 1, "verdict": "supported", "supported_by": [1], "quote": "330 metres tall"}])
        ev = await _run(llm, answer="The tower is 330 metres tall [1].")
        assert ev.citation_correctness.score == 1.0


class TestCorrectnessAndRelevance:
    async def test_reference_based_correctness_is_labelled(self):
        ev = await _run(_llm([], []), answer="Hedge. (Inference)", ref="330 metres")
        assert ev.answer_correctness.score == 0.8
        assert "reference" in ev.answer_correctness.explanation.lower() or "reference" in str(ev.answer_correctness.metric).lower()

    async def test_without_reference_it_is_labelled_evidence_based(self):
        ev = await _run(_llm([_claim(1, "x", inf=True)], []), answer="x (Inference)")
        assert "evidence-based" in (ev.answer_correctness.explanation + ev.answer_correctness.metric).lower()

    async def test_relevance_judge_failure_is_na(self):
        def boom(_p):
            raise RuntimeError("down")
        ev = await _run(_llm([_claim(1, "x", inf=True)], [], eval_relevance=boom), answer="x (Inference)")
        assert ev.answer_relevance.score is None and ev.answer_relevance.status != MetricStatus.OK
