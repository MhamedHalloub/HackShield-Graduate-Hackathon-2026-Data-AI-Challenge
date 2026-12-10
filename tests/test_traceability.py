"""Blind arbiter + citation validator (EVALUATOR_GUIDE 'Verification de la tracabilite')."""
import inspect
import json
import shutil

from conftest import ROOT, load_one
from vericlaim import arbiter
from vericlaim.models import EvidenceStore
from vericlaim.orchestrator import Options, build_store, decide, run
from vericlaim.validation import check_decision, store_schema_errors


def test_arbiter_module_cannot_read_files():
    src = inspect.getsource(arbiter)
    for forbidden in ("open(", "Path(", "read_text", "read_bytes", "from .ingest", "import os", ".attachments", "claim.form"):
        assert forbidden not in src, forbidden
    sig = inspect.signature(arbiter.decide_rules)
    assert list(sig.parameters) == ["store", "index"]


def test_arbiter_runs_with_raw_files_deleted(workdir, index):
    """Minimal test from ARCHITECTURE.md: run the arbiter with raw pieces unavailable."""
    claim = load_one(workdir, "CLM-SYN-001")
    full = run(claim, index)
    store_json = full.store.model_dump_json()
    shutil.rmtree(workdir / "sample-claim")  # raw pieces gone
    store = EvidenceStore.model_validate_json(store_json)
    rec, errors, *_ = decide(store, index, Options())
    assert rec.model_dump() == full.decision.model_dump()
    assert errors == []


def test_every_citation_exists(jury_claims, index):
    for claim in jury_claims.values():
        res = run(claim, index)
        ids = res.store.ids()
        for c in res.decision.citations:
            assert c in ids or c in index, c


def test_store_matches_official_schema(jury_claims, index):
    for claim in jury_claims.values():
        assert store_schema_errors(run(claim, index).store) == []


def test_invented_citation_is_rejected(jury_claims, index):
    res = run(jury_claims["CLM-SYN-001"], index)
    bad = res.decision.model_copy(deep=True)
    bad.reasoning[0].citations.append("ev-pdf-invented-proof")
    bad.citations.append("ev-pdf-invented-proof")
    errors = check_decision(bad, res.store, index)
    assert any("ev-pdf-invented-proof" in e for e in errors)
    bad2 = res.decision.model_copy(deep=True)
    bad2.reasoning[0].citations.append("C-99")
    bad2.citations.append("C-99")
    assert any("C-99" in e for e in check_decision(bad2, res.store, index))


def test_unsupported_amount_is_detected(jury_claims, index):
    res = run(jury_claims["CLM-SYN-001"], index)
    bad = res.decision.model_copy(deep=True)
    bad.reasoning[-1].statement = "Montant eligible = 9999 EUR."
    assert any(e.startswith("unsupported") for e in check_decision(bad, res.store, index))


def test_orchestrator_blocks_decision_with_invalid_citation(jury_claims, index, monkeypatch):
    from vericlaim import orchestrator

    real = arbiter.decide_rules

    def lying_arbiter(store, idx):
        rec, retrieval = real(store, idx)
        rec.reasoning[0].citations.append("ev-image-hallucinated")
        rec.citations.append("ev-image-hallucinated")
        return rec, retrieval

    monkeypatch.setattr(orchestrator.arbiter, "decide_rules", lying_arbiter)
    d = run(jury_claims["CLM-SYN-001"], index).decision
    assert d.route == "human_review" and d.decision == "undetermined"
    assert "citation_invalid" in [s.value for s in d.error_states]


def test_cited_clauses_are_retrieved(jury_claims, index):
    for claim in jury_claims.values():
        res = run(claim, index)
        assert all(r["retrieved"] for r in res.retrieval), res.retrieval


def test_orchestrator_blocks_decision_with_unsupported_number(jury_claims, index):
    from vericlaim.orchestrator import guard

    res = run(jury_claims["CLM-SYN-001"], index)
    bad = res.decision.model_copy(deep=True)
    bad.reasoning[-1].statement = "Montant eligible = 1850 EUR - franchise 300 EUR = 9999 EUR."
    rec, errors = guard(bad, res.store, index, res.retrieval)
    assert rec.route == "human_review" and rec.eligible_amount_eur is None
    assert any(e.startswith("unsupported") for e in errors)


def test_clause_only_step_cannot_invent_a_number(jury_claims, index):
    res = run(jury_claims["CLM-SYN-003"], index)  # fraud review: last step cites only clauses
    bad = res.decision.model_copy(deep=True)
    bad.reasoning[-1].statement += " Montant a verser : 12 345 EUR."
    assert any(e.startswith("unsupported") for e in check_decision(bad, res.store, index))


def test_eligible_amount_must_come_from_reasoning(jury_claims, index):
    res = run(jury_claims["CLM-SYN-001"], index)
    bad = res.decision.model_copy(deep=True)
    bad.eligible_amount_eur = 12345.0
    assert any("eligible amount" in e for e in check_decision(bad, res.store, index))


def test_blocked_decision_keeps_fraud_referral(jury_claims, index):
    from vericlaim.orchestrator import guard

    res = run(jury_claims["CLM-SYN-003"], index)
    bad = res.decision.model_copy(deep=True)
    bad.reasoning[0].citations.append("ev-image-hallucinated")
    bad.citations.append("ev-image-hallucinated")
    rec, _ = guard(bad, res.store, index, res.retrieval)
    assert rec.route == "fraud_review" and rec.eligible_amount_eur is None


def test_no_automatic_payment_when_photo_zone_is_unknown(jury_claims, index):
    res = run(jury_claims["CLM-SYN-001"], index)
    assert res.decision.route == "automatic"  # the drawing says which side is damaged
    store = res.store.model_copy(deep=True)
    for e in store.evidences:
        if e.attributes.get("kind") == "image_damage":
            e.attributes["sides"], e.attributes["zone"] = [], ""
    rec, _ = arbiter.decide_rules(store, index)
    assert rec.route == "human_review" and rec.eligible_amount_eur is None
    assert check_decision(rec, store, index) == []
    old = arbiter.ZONE_POLICY
    try:
        arbiter.ZONE_POLICY = "flag"
        rec, _ = arbiter.decide_rules(store, index)
        assert rec.route == "automatic" and "non verifiee" in rec.explanation
    finally:
        arbiter.ZONE_POLICY = old
