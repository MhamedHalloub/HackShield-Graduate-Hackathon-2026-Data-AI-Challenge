"""The four mandatory cases of EVALUATOR_GUIDE.md, checked against expected-results.json."""
import json

import pytest

from conftest import SYN
from vericlaim.orchestrator import run

EXPECTED = {e["claim_id"]: e for e in json.loads((SYN / "expected-results.json").read_text(encoding="utf-8"))}


@pytest.mark.parametrize("claim_id", sorted(EXPECTED))
def test_expected_outcome(claim_id, jury_claims, index):
    exp = EXPECTED[claim_id]
    res = run(jury_claims[claim_id], index)
    d = res.decision
    assert d.decision == exp["coverage_decision"]
    assert d.route == exp["route"]
    assert d.fraud_risk == exp["fraud_risk"]
    for c in exp["required_citations"]:
        assert c in d.citations, f"{claim_id} must cite {c}"
    assert res.validation_errors == []


def test_syn001_applies_deductible(jury_claims, index):
    d = run(jury_claims["CLM-SYN-001"], index).decision
    assert d.eligible_amount_eur == 1850 - 300
    assert "C-05" in d.citations and "ev-policy-deductible" in d.citations


def test_syn002_does_not_invent(jury_claims, index):
    d = run(jury_claims["CLM-SYN-002"], index).decision
    assert d.eligible_amount_eur is None
    assert not any(c.startswith("ev-pdf") for c in d.citations)  # there is no estimate to cite


def test_syn003_flags_contradictions_without_accusing(jury_claims, index):
    res = run(jury_claims["CLM-SYN-003"], index)
    codes = {s.code for s in res.store.fraud.details}
    assert {"estimate_before_incident", "amount_mismatch_major"} <= codes
    assert res.store.consistency.status == "inconsistent"
    text = (res.decision.explanation + res.letter).lower()
    assert "fraude av" not in text and "fraudulent" not in text
    assert "ne prejuge pas" in res.letter or "aucune conclusion de fraude" in text


def test_syn004_cites_exclusion(jury_claims, index):
    d = run(jury_claims["CLM-SYN-004"], index).decision
    assert d.decision == "not_covered" and "C-02" in d.citations and d.eligible_amount_eur == 0
