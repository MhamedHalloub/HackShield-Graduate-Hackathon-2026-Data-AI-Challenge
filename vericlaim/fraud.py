"""Fraud aggregator: explainable risk score from named signals.

score = 1 - prod(1 - w_i)  (noisy-OR): each signal adds independent evidence,
the score never reaches 1 and is fully decomposable. A score is a reason to
send the file to a human investigator, never a proof of fraud (clause C-04).
Weights are set on the *dev* split only (see eval/), never on the test split.
"""
from __future__ import annotations

from datetime import date

from .models import Consistency, EvidenceStore, Fraud, FraudSignal

WEIGHTS = {
    "estimate_before_incident": 0.55,
    "declared_before_incident": 0.50,
    "amount_mismatch_major": 0.45,
    "zone_mismatch_estimate_image": 0.40,
    "document_injection": 0.40,
    "image_no_damage": 0.30,
    "zone_mismatch_description_image": 0.20,
    "severity_mismatch": 0.20,
    "type_mismatch": 0.20,
    "amount_mismatch_minor": 0.10,
    "late_declaration": 0.15,
    "estimate_long_after_incident": 0.10,
    "policy_recent": 0.15,
    "high_amount": 0.10,
}
REVIEW_THRESHOLD = 0.50  # >= : fraud review when there is a payout at stake
MEDIUM_THRESHOLD = 0.20
HIGH_AMOUNT_EUR = 8000
RECENT_POLICY_DAYS = 30


def score(store: EvidenceStore, consistency: Consistency) -> Fraud:
    details: list[FraudSignal] = []
    for f in consistency.details:
        w = WEIGHTS.get(f["code"])
        if w:
            details.append(FraudSignal(code=f["code"], weight=w, description=f["message"],
                                       evidence_ids=f["evidence_ids"]))
    declared = store.first("declared_amount")
    if declared and declared.attributes["amount_eur"] >= HIGH_AMOUNT_EUR:
        details.append(FraudSignal(code="high_amount", weight=WEIGHTS["high_amount"],
                                   description=f"Montant eleve ({declared.attributes['amount_eur']:.0f} EUR).",
                                   evidence_ids=[declared.evidence_id]))
    period, inc = store.first("policy_period"), store.first("incident_date")
    if period and inc and period.attributes.get("from"):
        try:
            gap = (date.fromisoformat(inc.attributes["date"]) - date.fromisoformat(period.attributes["from"])).days
            if 0 <= gap < RECENT_POLICY_DAYS:
                details.append(FraudSignal(code="policy_recent", weight=WEIGHTS["policy_recent"],
                                           description=f"Sinistre {gap} jours apres la prise d'effet de la police.",
                                           evidence_ids=[period.evidence_id, inc.evidence_id]))
        except ValueError:
            pass
    p = 1.0
    for d in details:
        p *= 1 - d.weight
    s = round(1 - p, 3)
    return Fraud(score=s, signals=[f"[{d.code} +{d.weight:.2f}] {d.description} ({', '.join(d.evidence_ids)})"
                                   for d in details], details=details)


def level(s: float) -> str:
    return "high" if s >= REVIEW_THRESHOLD else "medium" if s >= MEDIUM_THRESHOLD else "low"
