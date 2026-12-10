"""Deterministic orchestrator (code, not a model).

Static graph:  ingest -> [form | policy | document | image] (parallel)
               -> EvidenceStore (schema-validated) -> auditor -> fraud
               -> blind arbiter -> citation validator -> letter

Each specialist failure becomes an explicit state; the graph always runs to
the end and produces a usable output (worst case: human review).
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import arbiter, auditor, fraud, letter
from .agents import document, form, image

arbiter.ZONE_POLICY = os.environ.get("VERICLAIM_ZONE_POLICY", "strict")
from .agents.base import AgentResult
from .contract import ClauseIndex
from .ingest import ClaimFile
from .models import AgentIssue, DecisionRecord, ErrorState, EvidenceStore, ReasoningStep
from .validation import check_decision, store_schema_errors

# Rough cost model for the local stack (electricity of a 140 W laptop GPU at 0.15 EUR/kWh)
EUR_PER_GPU_SECOND = 140 / 3600 / 1000 * 0.15


@dataclass
class Options:
    use_llm_extraction: bool = False
    use_vlm: bool = False
    arbiter: str = "rules"  # rules | llm
    agent_retries: int = 1


@dataclass
class RunResult:
    decision: DecisionRecord
    store: EvidenceStore
    letter: str
    stages: list[dict] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)
    retrieval: list[dict] = field(default_factory=list)
    latency_s: float = 0.0
    model_calls: int = 0
    regenerations: int = 0
    est_cost_eur: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.model_dump(mode="json"),
            "evidence_store": self.store.model_dump(mode="json"),
            "letter": self.letter, "stages": self.stages, "validation_errors": self.validation_errors,
            "retrieval": self.retrieval, "latency_s": round(self.latency_s, 4), "model_calls": self.model_calls,
            "regenerations": self.regenerations, "est_cost_eur": round(self.est_cost_eur, 6),
        }


def _run_agent(name: str, fn: Callable[[], AgentResult], retries: int) -> tuple[AgentResult, dict]:
    t0 = time.perf_counter()
    last = None
    for attempt in range(retries + 1):
        try:
            res = fn()
            return res, {"stage": name, "status": "ok" if not res.issues else "degraded", "attempts": attempt + 1,
                         "latency_s": round(time.perf_counter() - t0, 4), "evidences": len(res.evidences),
                         "issues": [i.state.value for i in res.issues]}
        except Exception as exc:  # crash of a specialist must not crash the graph
            last = exc
    res = AgentResult(agent=name, issues=[AgentIssue(agent=name, state=ErrorState.EXTRACTION_FAILED,
                                                     message=f"agent crashed: {type(last).__name__}: {last}")])
    return res, {"stage": name, "status": "failed", "attempts": retries + 1,
                 "latency_s": round(time.perf_counter() - t0, 4), "evidences": 0, "issues": ["extraction_failed"]}


def build_store(claim: ClaimFile, opts: Options) -> tuple[EvidenceStore, list[dict], int, int]:
    jobs = {
        "form": lambda: form.run_form(claim),
        "policy": lambda: form.run_policy(claim),
        "document": lambda: document.run(claim, use_llm=opts.use_llm_extraction),
        "image": lambda: image.run(claim, use_vlm=opts.use_vlm),
    }
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {n: pool.submit(_run_agent, n, fn, opts.agent_retries) for n, fn in jobs.items()}
        results = {n: f.result() for n, f in futures.items()}
    evidences, issues, stages = [], list(claim.issues), []
    calls = regens = 0
    for name in jobs:  # fixed order => reproducible store
        res, stage = results[name]
        evidences += res.evidences
        issues += res.issues
        stages.append(stage)
        calls += res.calls
        regens += res.regenerations
    store = EvidenceStore(claim_id=claim.claim_id, evidences=evidences, issues=issues)
    return store, stages, calls, regens


def guard(rec: DecisionRecord, store: EvidenceStore, index: ClauseIndex,
          retrieval: list[dict] | None = None) -> tuple[DecisionRecord, list[str]]:
    """Last gate before a decision leaves: an invalid citation or a number the cited evidence does not
    support means the decision cannot be verified, so it is replaced by a human review."""
    errors = check_decision(rec, store, index, retrieval or [])
    blocking = [e for e in errors if e.startswith(("citation_invalid", "unsupported"))]
    if blocking:  # never let an unverifiable decision through
        # the route comes from the store, not from the rejected record: a fraud referral is never lost
        suspicious = (store.consistency is not None and store.consistency.status == "inconsistent") or             (store.fraud is not None and store.fraud.score >= fraud.REVIEW_THRESHOLD)
        rec = rec.model_copy(update={
            "decision": "undetermined", "route": "fraud_review" if suspicious else "human_review",
            "needs_human_review": True,
            "eligible_amount_eur": None, "confidence": 0.0,
            "error_states": sorted(set(rec.error_states) | {ErrorState.CITATION_INVALID, ErrorState.NEEDS_HUMAN_REVIEW},
                                   key=lambda s: s.value),
            "explanation": "Decision rejetee : elle n'est pas verifiable. " + "; ".join(blocking[:3]),
        })
    return rec, errors


def decide(store: EvidenceStore, index: ClauseIndex, opts: Options) -> tuple[DecisionRecord, list[str], list[dict], int, int]:
    """Blind part of the graph: only the EvidenceStore crosses this line."""
    rec, retrieval = arbiter.decide_rules(store, index)
    calls = regen = 0
    if opts.arbiter == "llm":
        from . import llm
        stats = llm.LLMStats()
        llm_rec, regen = arbiter.decide_llm(store, index, lambda r: check_decision(r, store, index, support=False),
                                            stats=stats)
        calls = stats.calls
        if llm_rec is not None:
            rec, retrieval = llm_rec, []
        else:
            rec = rec.model_copy(update={"explanation": rec.explanation + " (arbitre LLM indisponible ou "
                                         "citations invalides apres regeneration : decision des regles)"})
    rec, errors = guard(rec, store, index, retrieval)
    return rec, errors, retrieval, calls, regen


def run(claim: ClaimFile, index: ClauseIndex | None = None, opts: Options | None = None) -> RunResult:
    opts = opts or Options()
    index = index or ClauseIndex.from_markdown()
    t0 = time.perf_counter()
    store, stages, calls, regens = build_store(claim, opts)

    t = time.perf_counter()
    consistency = auditor.audit(store)
    store = store.model_copy(update={"consistency": consistency})
    store = store.model_copy(update={"fraud": fraud.score(store, consistency)})
    stages.append({"stage": "auditor+fraud", "status": "ok", "latency_s": round(time.perf_counter() - t, 4),
                   "consistency": consistency.status, "fraud_score": store.fraud.score})

    schema_errors = store_schema_errors(store)
    stages.append({"stage": "schema", "status": "ok" if not schema_errors else "failed", "errors": schema_errors})
    if schema_errors:
        store = store.model_copy(update={"issues": store.issues + [AgentIssue(
            agent="schema", state=ErrorState.EXTRACTION_FAILED, message="; ".join(schema_errors[:3]))]})

    t = time.perf_counter()
    rec, errors, retrieval, c2, r2 = decide(store, index, opts)
    stages.append({"stage": f"arbiter:{rec.arbiter}", "status": "ok" if not errors else "flagged",
                   "latency_s": round(time.perf_counter() - t, 4), "validation_errors": errors})
    calls += c2
    regens += r2
    if any(i.state == ErrorState.LOW_QUALITY for i in store.issues) and ErrorState.LOW_QUALITY not in rec.error_states:
        rec = rec.model_copy(update={"error_states": rec.error_states + [ErrorState.LOW_QUALITY]})
    total = time.perf_counter() - t0
    gpu_s = sum(s.get("latency_s", 0) for s in stages if s["stage"] == "image") + (total if calls else 0)
    return RunResult(decision=rec, store=store, letter=letter.draft(rec), stages=stages, validation_errors=errors,
                     retrieval=retrieval, latency_s=total, model_calls=calls, regenerations=regens,
                     est_cost_eur=gpu_s * EUR_PER_GPU_SECOND)


__all__ = ["Options", "RunResult", "run", "decide", "build_store", "ReasoningStep", "Path"]
