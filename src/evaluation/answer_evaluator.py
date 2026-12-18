"""Answer-quality evaluation (separate from generation).

Method: (1) extract atomic claims from the answer, (2) judge each claim against the
numbered evidence and require a verbatim supporting quote, which is then checked
programmatically against the evidence text (a quote that is not really in the
evidence downgrades the verdict). Scores come only from these checks or are N/A
with an explanation - nothing is ever filled in with a default.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from src.core.interfaces import LLMClient
from src.core.models import AnswerEvaluation, Citation, MetricResult, MetricStatus, SourceType
from src.generation.citation_manager import CitationManager
from src.monitoring.logger import logger

EXTRACT_PROMPT = """Split the ANSWER into atomic factual claims (one verifiable statement each).
Mark claims the answer itself labels "(Inference)" or that are pure hedges/refusals appropriately.
For each claim list the citation numbers [n] attached to it in the answer.
Return ONLY JSON: {{"claims": [{{"id": 1, "text": "...", "cited": [1], "is_inference": false}}]}}

QUESTION: {question}
ANSWER:
{answer}"""

VERIFY_PROMPT = """Check each claim strictly against the EVIDENCE. For every claim return:
- verdict: "supported" (evidence states it), "contradicted" (evidence states the opposite) or
  "unsupported" (evidence neither states nor contradicts it)
- supported_by: evidence numbers that support it (empty unless supported)
- quote: a short VERBATIM quote from the evidence that supports or contradicts it ("" if none)
Return ONLY JSON: {{"results": [{{"id": 1, "verdict": "...", "supported_by": [1], "quote": "..."}}]}}

EVIDENCE:
{evidence}

CLAIMS:
{claims}"""

RELEVANCE_PROMPT = """Rate how completely and directly the ANSWER addresses the QUESTION, from 0.0
to 1.0 (ignore whether it is factually correct). Return ONLY JSON:
{{"score": <0-1>, "explanation": "<one or two sentences>"}}

QUESTION: {question}
ANSWER:
{answer}"""

CORRECT_REF_PROMPT = """Compare the ANSWER with the REFERENCE answer. Score factual agreement from 0.0
(wrong/contradicts) to 1.0 (all key facts match). Return ONLY JSON:
{{"score": <0-1>, "explanation": "<short>", "missing": ["..."], "incorrect": ["..."]}}

QUESTION: {question}
REFERENCE: {reference}
ANSWER: {answer}"""

CORRECT_EVID_PROMPT = """Using ONLY the EVIDENCE, assess whether the ANSWER correctly answers the
QUESTION. Score 0.0-1.0. Return ONLY JSON: {{"score": <0-1>, "explanation": "<short>"}}

QUESTION: {question}
EVIDENCE:
{evidence}
ANSWER: {answer}"""

_PAGE_RE = re.compile(r"\bpages?\s+(\d+)(?:\s*[-–]\s*(\d+))?", re.I)


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def _json(raw: str) -> Any:
    return json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip())


def _na(name: str, why: str, status: MetricStatus = MetricStatus.NOT_AVAILABLE) -> MetricResult:
    return MetricResult(metric=name, score=None, status=status, explanation=why)


class AnswerEvaluator:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm
        self.cites = CitationManager()

    async def evaluate(
        self,
        question: str,
        answer: str,
        citations: list[Citation],
        reference_answer: str | None = None,
    ) -> AnswerEvaluation:
        start = time.perf_counter()
        evidence = "\n\n".join(f"[{c.id}] {c.text}" for c in citations)
        claim_info = await self._claims(question, answer, citations, evidence)

        faith, halluc = self._faithfulness_metrics(claim_info)
        relevance = await self._relevance(question, answer)
        correctness = await self._correctness(question, answer, evidence, reference_answer)
        citation = self._citation_correctness(answer, citations, claim_info)
        return AnswerEvaluation(
            query=question, answer=answer, reference_answer=reference_answer,
            faithfulness=faith, hallucination_rate=halluc, answer_correctness=correctness,
            answer_relevance=relevance, citation_correctness=citation,
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    # -------------------------------------------------------------- claims
    async def _claims(
        self, question: str, answer: str, citations: list[Citation], evidence: str
    ) -> dict[str, Any]:
        """Returns {"error": str} or {"claims": [...verified...]}."""
        if not answer.strip():
            return {"error": "The answer is empty."}
        try:
            claims = _json(await self.llm.generate(
                EXTRACT_PROMPT.format(question=question, answer=answer),
                temperature=0.0, json_mode=True, purpose="eval_claims",
            ))["claims"]
        except Exception as exc:
            logger.warning("Claim extraction failed", error=str(exc)[:120])
            return {"error": f"Claim extraction failed: {type(exc).__name__}"}
        factual = [c for c in claims if not c.get("is_inference")]
        if not factual:
            return {"claims": [], "inference_count": len(claims)}
        if not citations:
            return {"error": "No retrieved evidence was available to verify claims against."}
        try:
            verdicts = {
                int(v["id"]): v for v in _json(await self.llm.generate(
                    VERIFY_PROMPT.format(
                        evidence=evidence,
                        claims=json.dumps([{"id": c["id"], "text": c["text"]} for c in factual]),
                    ),
                    temperature=0.0, json_mode=True, purpose="eval_verify",
                ))["results"]
            }
        except Exception as exc:
            logger.warning("Claim verification failed", error=str(exc)[:120])
            return {"error": f"Claim verification failed: {type(exc).__name__}"}

        by_id = {c.id: c for c in citations}
        norm_evidence = {c.id: _norm(c.text) for c in citations}
        verified = []
        for c in factual:
            v = verdicts.get(int(c["id"]))
            verdict = (v or {}).get("verdict", "unsupported")
            quote = (v or {}).get("quote", "") or ""
            supported_by = [i for i in (v or {}).get("supported_by", []) if i in by_id]
            note = ""
            if verdict in ("supported", "contradicted"):
                q = _norm(quote)
                pool = [norm_evidence[i] for i in (supported_by or list(by_id))]
                if not q or not any(q in p for p in pool):
                    # The judge's evidence quote is not in the sources: do not trust it.
                    note = "judge quote not found in evidence; treated as unsupported"
                    verdict, supported_by = "unsupported", []
            verified.append({
                "id": c["id"], "text": c["text"], "cited": [int(i) for i in c.get("cited", [])],
                "verdict": verdict, "supported_by": supported_by, "quote": quote, "note": note,
            })
        return {"claims": verified, "inference_count": len(claims) - len(factual)}

    def _faithfulness_metrics(self, info: dict[str, Any]) -> tuple[MetricResult, MetricResult]:
        if "error" in info:
            return (_na("faithfulness", info["error"], MetricStatus.ERROR),
                    _na("hallucination_rate", info["error"], MetricStatus.ERROR))
        claims = info["claims"]
        if not claims:
            why = "The answer contains no verifiable factual claims (only inferences/hedges)."
            return _na("faithfulness", why), _na("hallucination_rate", why)
        n = len(claims)
        sup = [c for c in claims if c["verdict"] == "supported"]
        con = [c for c in claims if c["verdict"] == "contradicted"]
        uns = [c for c in claims if c["verdict"] == "unsupported"]
        evidence_rows = [f"[{','.join(map(str, c['supported_by']))}] {c['quote']}" for c in sup]
        faith = MetricResult(
            metric="faithfulness", score=len(sup) / n, status=MetricStatus.ESTIMATED,
            explanation=f"{len(sup)} of {n} factual claims are supported by the retrieved evidence "
                        "(LLM-judged, supporting quotes machine-verified).",
            supporting_evidence=evidence_rows,
            unsupported_claims=[c["text"] for c in uns + con],
            details={"claims": claims, "inference_claims_excluded": info.get("inference_count", 0)},
        )
        halluc = MetricResult(
            metric="hallucination_rate", score=(len(uns) + len(con)) / n, status=MetricStatus.ESTIMATED,
            explanation=f"{len(uns)} unsupported and {len(con)} contradicted of {n} claims. "
                        "Unsupported means the evidence does not state it; contradicted means the "
                        "evidence states the opposite.",
            unsupported_claims=[c["text"] for c in uns],
            details={"unsupported": len(uns), "contradicted": len(con),
                     "contradicted_claims": [{"claim": c["text"], "evidence": c["quote"]} for c in con]},
        )
        return faith, halluc

    # ------------------------------------------------------ other metrics
    async def _scored(self, name: str, prompt: str, purpose: str) -> tuple[float, dict[str, Any]] | MetricResult:
        try:
            data = _json(await self.llm.generate(prompt, temperature=0.0, json_mode=True, purpose=purpose))
            score = float(data["score"])
            if not 0.0 <= score <= 1.0:
                raise ValueError("score out of range")
            return score, data
        except Exception as exc:
            return _na(name, f"Evaluation failed: {type(exc).__name__}: {str(exc)[:100]}", MetricStatus.ERROR)

    async def _relevance(self, question: str, answer: str) -> MetricResult:
        if not answer.strip():
            return _na("answer_relevance", "The answer is empty.")
        res = await self._scored("answer_relevance", RELEVANCE_PROMPT.format(question=question, answer=answer), "eval_relevance")
        if isinstance(res, MetricResult):
            return res
        score, data = res
        return MetricResult(metric="answer_relevance", score=score, status=MetricStatus.ESTIMATED,
                            explanation=str(data.get("explanation", "")))

    async def _correctness(
        self, question: str, answer: str, evidence: str, reference: str | None
    ) -> MetricResult:
        if not answer.strip():
            return _na("answer_correctness", "The answer is empty.")
        if reference:
            res = await self._scored(
                "answer_correctness",
                CORRECT_REF_PROMPT.format(question=question, reference=reference, answer=answer),
                "eval_correct_ref")
            if isinstance(res, MetricResult):
                return res
            score, data = res
            return MetricResult(
                metric="answer_correctness", score=score, status=MetricStatus.ESTIMATED,
                explanation=f"Compared with the provided reference answer (LLM-judged). {data.get('explanation', '')}",
                unsupported_claims=[str(x) for x in data.get("incorrect", [])],
                details={"basis": "reference", "missing": data.get("missing", [])})
        if not evidence.strip():
            return _na("answer_correctness",
                       "No reference answer and no retrieved evidence: correctness cannot be assessed.")
        res = await self._scored(
            "answer_correctness",
            CORRECT_EVID_PROMPT.format(question=question, evidence=evidence, answer=answer),
            "eval_correct_evid")
        if isinstance(res, MetricResult):
            return res
        score, data = res
        return MetricResult(
            metric="answer_correctness", score=score, status=MetricStatus.ESTIMATED,
            explanation="Evidence-based LLM assessment (no reference answer was provided; this is "
                        f"not objective correctness). {data.get('explanation', '')}",
            details={"basis": "evidence_llm"})

    # ------------------------------------------------- citation correctness
    def _citation_correctness(
        self, answer: str, citations: list[Citation], info: dict[str, Any]
    ) -> MetricResult:
        validation = self.cites.validate(answer, citations)
        cited = validation.cited_ids + validation.invalid_ids
        if not cited:
            return _na("citation_correctness", "The answer contains no citations to evaluate.")
        by_id = {c.id: c for c in citations}
        checks = len(cited)
        correct = len(validation.cited_ids)
        problems = [f"[{i}] does not exist among the retrieved sources" for i in validation.invalid_ids]

        # Page numbers mentioned in a sentence must match the page of the source cited there.
        page_issues = 0
        for sent in re.split(r"(?<=[.!?])\s+", answer):
            ids = [i for i in self.cites.parse_ids(sent) if i in by_id and by_id[i].source_type == SourceType.PDF]
            for m in _PAGE_RE.finditer(sent):
                lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
                if ids and not any(self._page_overlap(by_id[i].page, lo, hi) for i in ids):
                    page_issues += 1
                    problems.append(f"page {lo} mentioned but cited source pages are "
                                    f"{', '.join(by_id[i].page for i in ids)}")
        checks += page_issues
        details: dict[str, Any] = {
            "cited_ids": validation.cited_ids, "invalid_ids": validation.invalid_ids,
            "page_mismatches": page_issues,
        }

        support_note = "Source-support check unavailable (claim verification did not run)."
        if "claims" in info:
            tested = [c for c in info["claims"] if c["cited"]]
            ok = sum(1 for c in tested if set(c["cited"]) & set(c["supported_by"]))
            for c in tested:
                if not set(c["cited"]) & set(c["supported_by"]):
                    problems.append(f"claim '{c['text'][:80]}' is not supported by cited source(s) {c['cited']}")
            checks += len(tested)
            correct += ok
            details["claims_with_supporting_citation"] = f"{ok}/{len(tested)}"
            support_note = f"{ok}/{len(tested)} cited claims are supported by their cited source."
        web = [c for c in citations if c.source_type == SourceType.WEB and c.id in validation.cited_ids]
        details["web_citations"] = [c.url for c in web]
        return MetricResult(
            metric="citation_correctness", score=correct / checks if checks else None,
            status=MetricStatus.ESTIMATED,
            explanation=f"Existence and page numbers checked programmatically; {support_note}",
            unsupported_claims=problems, details=details,
        )

    @staticmethod
    def _page_overlap(page_label: str, lo: int, hi: int) -> bool:
        parts = [int(p) for p in re.findall(r"\d+", page_label)]
        if not parts:
            return False
        p_lo, p_hi = parts[0], parts[-1]
        return not (hi < p_lo or lo > p_hi)
