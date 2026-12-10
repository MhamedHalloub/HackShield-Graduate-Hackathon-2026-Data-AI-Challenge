"""Blind arbiter.

It receives ONLY the validated EvidenceStore and the clause index of the
contract. It has no access to claim files, attachments or paths: this module
imports nothing that can read the filesystem (enforced by a test).

Two implementations share the same output contract (``DecisionRecord``):
* ``decide_rules``: deterministic decision table (default, auditable);
* ``decide_llm``:   local LLM with forced citations; its output is validated
  by ``validation.check_decision`` and regenerated when a citation is invalid.
"""
from __future__ import annotations

import json
from datetime import date
from typing import Literal

from pydantic import BaseModel

from . import fraud as fraud_mod
from . import llm
from .contract import ClauseIndex
from .models import DecisionRecord, ErrorState, EvidenceStore, ReasoningStep
from .vocab import INCIDENT_TO_COVERAGE

MIN_EVIDENCE_CONFIDENCE = 0.6
ATTACHMENT_STATES = {ErrorState.LOW_QUALITY, ErrorState.EXTRACTION_FAILED, ErrorState.INVALID_INPUT}


def _d(s):
    try:
        return date.fromisoformat(str(s)[:10])
    except (TypeError, ValueError):
        return None


class _Builder:
    def __init__(self, store: EvidenceStore, index: ClauseIndex):
        self.store, self.index = store, index
        self.steps: list[ReasoningStep] = []
        self.retrieval: list[dict] = []

    def step(self, statement: str, *cites: str | None):
        self.steps.append(ReasoningStep(statement=statement, citations=[c for c in cites if c]))

    def clause(self, cid: str, topic: str) -> str:
        self.retrieval.append(self.index.retrieve_for(topic, cid))
        return cid

    def record(self, decision, route, explanation, conf, eligible=None, risk=None, errors=()):
        cites = list(dict.fromkeys(c for s in self.steps for c in s.citations))
        f = self.store.fraud
        return DecisionRecord(
            claim_id=self.store.claim_id, decision=decision, route=route, fraud_score=f.score,
            fraud_risk=risk or fraud_mod.level(f.score), fraud_signals=[d.code for d in f.details],
            eligible_amount_eur=eligible, citations=cites, confidence=round(conf, 2),
            needs_human_review=route != "automatic", explanation=explanation, reasoning=self.steps,
            error_states=list(errors), arbiter="rules")


# Photo zone policy for automatic payments. "strict": a covered claim is paid automatically only if a photo
# confirms WHERE the damage is (otherwise a zone-mismatch fraud cannot be seen). "flag": pay, but say the zone
# was not verified and lower the confidence. Set by the orchestrator (VERICLAIM_ZONE_POLICY).
ZONE_POLICY = "strict"


def decide_rules(store: EvidenceStore, index: ClauseIndex) -> tuple[DecisionRecord, list[dict]]:
    b = _Builder(store, index)
    g = store.first
    inc, itype, cov = g("incident_date"), g("incident_type"), g("policy_coverage")
    period, ded = g("policy_period"), g("policy_deductible")
    review = [ErrorState.NEEDS_HUMAN_REVIEW]

    # 0. cannot decide without the claim basics
    if not inc or not cov or not itype:
        missing = [n for n, e in (("date du sinistre", inc), ("police", cov), ("type de sinistre", itype)) if not e]
        b.step(f"Elements indispensables absents : {', '.join(missing)}. Une revue humaine est requise.",
               b.clause("C-03", "missing evidence requirement description"), *(e.evidence_id for e in (inc, cov, itype) if e))
        return b.record("undetermined", "human_review", "Dossier incomplet : decision impossible sans "
                        + ", ".join(missing) + ".", 0.5, risk="unknown",
                        errors=review + [ErrorState.INVALID_INPUT]), b.retrieval

    t = itype.attributes["type"]
    low_conf_type = itype.confidence < 0.7

    # 1. contractual exclusion (C-02)
    if t == "mechanical_failure":
        b.step(f"Le sinistre est une panne mecanique sans collision assuree.", itype.evidence_id)
        b.step("La clause C-02 exclut la panne mecanique sans collision de la garantie collision_damage.",
               b.clause("C-02", "mechanical failure engine excluded collision"), cov.evidence_id)
        if low_conf_type:
            return b.record("undetermined", "human_review", "Exclusion C-02 probable mais type de sinistre "
                            "deduit avec une confiance faible.", 0.55, errors=review), b.retrieval
        return b.record("not_covered", "automatic", "Panne mecanique sans collision : exclue par la clause C-02. "
                        "Aucun montant n'est du, le risque de fraude n'a donc pas d'impact financier.",
                        min(0.95, itype.confidence), eligible=0.0, risk="low"), b.retrieval

    # 2. policy period (C-01)
    inc_d = _d(inc.attributes["date"])
    if period:
        start, end = _d(period.attributes.get("from")), _d(period.attributes.get("to"))
        if inc_d and ((start and inc_d < start) or (end and inc_d > end)):
            b.step(f"Le sinistre du {inc_d} est hors de la periode de validite de la police "
                   f"({start} - {end}).", inc.evidence_id, period.evidence_id)
            b.step("La clause C-01 ne couvre que les sinistres survenus pendant la periode de validite.",
                   b.clause("C-01", "collision covered effective dates"))
            return b.record("not_covered", "automatic", "Sinistre survenu hors de la periode de validite (C-01).",
                            0.95, eligible=0.0, risk="low"), b.retrieval

    # 3. coverage present?
    needed = INCIDENT_TO_COVERAGE.get(t)
    if needed is None or needed not in cov.attributes.get("coverage", []):
        if t not in INCIDENT_TO_COVERAGE:
            b.step(f"Type de sinistre '{t}' non reconnu par le referentiel de garanties.", itype.evidence_id)
            b.step("Revue humaine requise.", b.clause("C-03", "evidence requirement human review"))
            return b.record("undetermined", "human_review", f"Type de sinistre '{t}' non pris en charge par "
                            "les regles automatiques.", 0.5, risk="unknown", errors=review), b.retrieval
        b.step(f"Le sinistre de type '{t}' necessite la garantie '{needed}', absente de la police.",
               itype.evidence_id, cov.evidence_id)
        b.step("La clause C-01 conditionne la prise en charge a la garantie collision.",
               b.clause("C-01", "collision damage covered"))
        return b.record("not_covered", "automatic", f"La garantie '{needed}' n'est pas souscrite.",
                        0.9 if not low_conf_type else 0.6, eligible=0.0, risk="low"), b.retrieval

    b.step(f"Sinistre '{t}' survenu le {inc_d}, pendant la periode de validite, garantie '{needed}' souscrite.",
           inc.evidence_id, itype.evidence_id, cov.evidence_id, period.evidence_id if period else None,
           b.clause("C-01", "collision damage covered effective dates consistent"))

    # 4. material contradictions -> fraud review (C-04), never an accusation
    fr = store.fraud
    if store.consistency.status == "inconsistent" or fr.score >= fraud_mod.REVIEW_THRESHOLD:
        sig_ids = list(dict.fromkeys(i for d in fr.details for i in d.evidence_ids))
        b.step(f"Contradictions materielles detectees ({', '.join(d.code for d in fr.details)}), "
               f"score de risque {fr.score:.2f}.", *sig_ids)
        b.step("La clause C-04 impose une revue fraude ; un signal n'est pas une preuve de fraude.",
               b.clause("C-04", "fraud review contradictions"))
        return b.record("undetermined", "fraud_review", "Transmis en revue fraude : "
                        + " ; ".join(store.consistency.issues[:3]).rstrip(".") + ". Aucune conclusion de fraude n'est tiree.",
                        0.85, risk="high", errors=review), b.retrieval

    # 5. evidence completeness (C-03)
    est = g("estimate_amount")
    damaged = [e for e in store.by_kind("image_damage") if e.attributes.get("damaged")]
    att_issues = [i for i in store.issues if i.state in ATTACHMENT_STATES]
    gaps = []
    if not est:
        gaps.append("un devis de reparation lisible")
    if not damaged:
        gaps.append("une photo montrant le dommage")
    if gaps or att_issues:
        _st = {"invalid_input": "invalide", "low_quality": "de qualite insuffisante", "extraction_failed": "illisible"}
        parts = []
        if gaps:
            parts.append("Il manque " + " et ".join(gaps) + ".")
        if att_issues:
            parts.append("Pieces inexploitables : " + ", ".join(
                f"{i.source_ref or i.agent} ({_st.get(i.state.value, i.state.value)})" for i in att_issues) + ".")
        msg = " ".join(parts)
        b.step(msg, *[e.evidence_id for e in store.by_kind("image_damage")], est.evidence_id if est else None)
        b.step("La clause C-03 : une piece manquante ne prouve pas la fraude mais impose une revue humaine.",
               b.clause("C-03", "missing evidence requirement human review"))
        errs = review + sorted({i.state for i in att_issues}, key=lambda s: s.value)
        return b.record("undetermined", "human_review", msg + " Aucune conclusion n'est inventee.", 0.6,
                        risk="unknown", errors=errs), b.retrieval

    # 6. soft doubts or weak evidence -> human review
    # several photos corroborate each other: the clearest one carries the photo evidence
    best_photo = max(damaged, key=lambda e: e.confidence)
    weak = [e for e in [est, best_photo, itype] if e.confidence < MIN_EVIDENCE_CONFIDENCE]
    if fr.score >= fraud_mod.MEDIUM_THRESHOLD or weak or store.consistency.status == "ambiguous" and fr.score > 0.15:
        reasons = [d.code for d in fr.details] + [f"confiance faible {e.evidence_id}" for e in weak]
        b.step(f"Doutes non bloquants : {', '.join(reasons)} (score {fr.score:.2f}).",
               *[i for d in fr.details for i in d.evidence_ids], *[e.evidence_id for e in weak])
        b.step("Revue humaine recommandee avant reglement.", b.clause("C-04", "review contradictions"))
        return b.record("undetermined", "human_review", "Revue humaine : " + ", ".join(reasons) + ".", 0.6,
                        errors=review), b.retrieval

    # 7. the photo must confirm where the damage is, or a zone-mismatch fraud is invisible
    located = [e for e in damaged if e.attributes.get("sides")]
    est_zone = g("estimate_zone")
    if not located and ZONE_POLICY == "strict":
        msg = ("La photo montre un dommage mais pas sa position sur le vehicule : impossible de verifier "
               "qu'il correspond a la zone " + (f"du devis ({est_zone.attributes['text']})" if est_zone else "declaree")
               + ". Un fait non verifie ne declenche pas de paiement automatique.")
        b.step(msg, *[e.evidence_id for e in damaged], est_zone.evidence_id if est_zone else None)
        b.step("La clause C-03 : une preuve insuffisante impose une revue humaine avant reglement.",
               b.clause("C-03", "missing evidence requirement human review"))
        return b.record("undetermined", "human_review", "Revue humaine : zone du dommage non verifiable sur la "
                        "photo ; le gestionnaire confirme la zone avant reglement.", 0.6, risk="low",
                        errors=review), b.retrieval

    # 8. covered: eligible = documented repair amount - deductible (C-05)
    amount = est.attributes["amount_eur"]
    decl = g("declared_amount")
    basis = min(amount, decl.attributes["amount_eur"]) if decl else amount
    deductible = ded.attributes["amount_eur"] if ded else 0.0
    eligible = max(0.0, basis - deductible)
    b.step(f"Le devis ({amount:.0f} EUR) et les photos ({', '.join(e.attributes.get('zone', '') for e in damaged)}) "
           f"concordent avec la declaration.", est.evidence_id, *[e.evidence_id for e in damaged],
           decl.evidence_id if decl else None)
    b.step(f"Montant eligible = {basis:.0f} EUR - franchise {deductible:.0f} EUR = {eligible:.0f} EUR.",
           est.evidence_id, ded.evidence_id if ded else None, b.clause("C-05", "deductible subtracted covered claim"))
    conf = min(e.confidence for e in [est, best_photo, itype, inc])
    note = ""
    if not located:  # ZONE_POLICY == "flag"
        conf = min(conf, 0.7)
        note = " Zone du dommage non verifiee sur la photo : controle a posteriori recommande."
    return b.record("covered", "automatic", f"Sinistre couvert (C-01). Montant eligible : devis de {basis:.0f} EUR "
                    f"moins la franchise de {deductible:.0f} EUR = {eligible:.0f} EUR (C-05).{note}",
                    min(0.97, conf), eligible=eligible), b.retrieval


# ----------------------------------------------------------------- LLM arbiter
class _LLMStep(BaseModel):
    statement: str
    citations: list[str]


class _LLMDecision(BaseModel):
    decision: Literal["covered", "not_covered", "undetermined"]
    route: Literal["automatic", "human_review", "fraud_review"]
    eligible_amount_eur: float | None
    explanation: str
    reasoning: list[_LLMStep]


SYSTEM = (
    "You are the blind arbiter of an auto-insurance claim system. You only see structured evidence and "
    "contract clauses. Every reasoning step MUST cite evidence ids (ev-...) and/or clause ids (C-..) that "
    "appear in the input. Never invent an id. Rules: an exclusion clause leads to not_covered; material "
    "contradictions or fraud score >= 0.5 lead to fraud_review (never accuse); missing or unusable evidence "
    "leads to human_review (C-03), including a damage photo whose zone on the car is unknown; a covered claim pays the repair estimate minus the deductible (C-05)."
)


def store_view(store: EvidenceStore) -> dict:
    """What the arbiter is allowed to see: structured findings only."""
    return {
        "claim_id": store.claim_id,
        "evidences": [{"id": e.evidence_id, "source": e.source_type, "claim": e.claim,
                       "confidence": e.confidence} for e in store.evidences],
        "consistency": {"status": store.consistency.status, "issues": store.consistency.issues},
        "fraud": {"score": store.fraud.score, "signals": store.fraud.signals},
        "agent_issues": [f"{i.agent}: {i.state.value} - {i.message}" for i in store.issues],
    }


def decide_llm(store: EvidenceStore, index: ClauseIndex, validate, max_regen: int = 2,
               stats: llm.LLMStats | None = None) -> tuple[DecisionRecord | None, int]:
    """Returns (decision or None, regenerations). ``validate`` returns a list of errors."""
    stats = stats or llm.LLMStats()
    clauses = "\n".join(f"{c.clause_id} - {c.title}: {c.text}" for c in index.clauses.values())
    prompt = f"EVIDENCE STORE:\n{json.dumps(store_view(store), ensure_ascii=False, indent=1)}\n\nCLAUSES:\n{clauses}"
    regen = 0
    feedback = ""
    for _ in range(max_regen + 1):
        ans = llm.chat_json(prompt + feedback, _LLMDecision, system=SYSTEM, stats=stats)
        if ans is None:
            return None, regen
        cites = list(dict.fromkeys(c for s in ans.reasoning for c in s.citations))
        rec = DecisionRecord(
            claim_id=store.claim_id, decision=ans.decision, route=ans.route, fraud_score=store.fraud.score,
            fraud_risk=fraud_mod.level(store.fraud.score), fraud_signals=[d.code for d in store.fraud.details],
            eligible_amount_eur=ans.eligible_amount_eur, citations=cites, confidence=0.7,
            needs_human_review=ans.route != "automatic", explanation=ans.explanation,
            reasoning=[ReasoningStep(statement=s.statement, citations=s.citations) for s in ans.reasoning],
            arbiter=f"llm:{llm.TEXT_MODEL}")
        errors = validate(rec)
        if not errors:
            return rec, regen
        regen += 1
        feedback = ("\n\nYOUR PREVIOUS ANSWER WAS REJECTED: " + "; ".join(errors[:5])
                    + ". Cite only ids present in the input.")
    return None, regen
