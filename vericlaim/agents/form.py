"""Form agent + policy agent: deterministic readers of structured data."""
from __future__ import annotations

from datetime import date

from ..ingest import ClaimFile
from ..models import AgentIssue, ErrorState, Evidence
from .. import vocab
from .base import AgentResult


def _parse_date(value) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def run_form(claim: ClaimFile) -> AgentResult:
    res = AgentResult(agent="form")
    f = claim.form
    ref = "claim.json#/incident"

    d = _parse_date(f.get("incident_date"))
    if d:
        res.evidences.append(Evidence(
            evidence_id="ev-form-incident-date", source_type="form", source_ref=f"{ref}/date",
            claim=f"La date du sinistre declaree est le {d.isoformat()}.", confidence=1.0,
            attributes={"kind": "incident_date", "date": d.isoformat()}, produced_by="form"))
    elif f.get("incident_date"):
        res.issues.append(AgentIssue(agent="form", state=ErrorState.INVALID_INPUT,
                                     message=f"unparseable incident date: {f.get('incident_date')!r}"))

    if f.get("description"):
        desc = str(f["description"])
        res.evidences.append(Evidence(
            evidence_id="ev-form-description", source_type="form", source_ref=f"{ref}/description",
            claim=f"Description declaree : \"{desc}\"", confidence=1.0,
            attributes={"kind": "description", "text": desc,
                        "sides": sorted(vocab.sides(desc)), "parts": sorted(vocab.parts(desc)),
                        "severity": vocab.severity_words(desc)},
            produced_by="form"))

    # incident type: declared, or classified from the description (routing step)
    declared_type = f.get("incident_type")
    if declared_type:
        res.evidences.append(Evidence(
            evidence_id="ev-form-incident-type", source_type="form", source_ref=f"{ref}/type",
            claim=f"Le type de sinistre declare est '{declared_type}'.", confidence=1.0,
            attributes={"kind": "incident_type", "type": declared_type, "method": "declared"},
            produced_by="form"))
    else:
        t, conf = vocab.classify_incident(f.get("description"))
        if t:
            res.evidences.append(Evidence(
                evidence_id="ev-form-incident-type", source_type="form", source_ref=f"{ref}/description",
                claim=f"Le type de sinistre deduit de la description est '{t}' (classification).",
                confidence=conf, attributes={"kind": "incident_type", "type": t, "method": "classified"},
                produced_by="form"))
        else:
            res.issues.append(AgentIssue(agent="form", state=ErrorState.NEEDS_HUMAN_REVIEW,
                                         message="incident type missing and not inferable from description"))

    amt = f.get("estimated_amount_eur")
    if amt is not None:
        try:
            amount = float(amt)
            res.evidences.append(Evidence(
                evidence_id="ev-form-declared-amount", source_type="form",
                source_ref="claim.json#/estimated_amount_eur",
                claim=f"Le montant declare par l'assure est de {amount:.0f} EUR.", confidence=1.0,
                attributes={"kind": "declared_amount", "amount_eur": amount}, produced_by="form"))
        except (TypeError, ValueError):
            res.issues.append(AgentIssue(agent="form", state=ErrorState.INVALID_INPUT,
                                         message=f"unparseable declared amount: {amt!r}"))

    da = _parse_date(f.get("declared_at"))
    if da:
        res.evidences.append(Evidence(
            evidence_id="ev-form-declared-at", source_type="form", source_ref="claim.json#/declared_at",
            claim=f"Le sinistre a ete declare le {da.isoformat()}.", confidence=1.0,
            attributes={"kind": "declared_at", "date": da.isoformat()}, produced_by="form"))
    return res


def run_policy(claim: ClaimFile) -> AgentResult:
    """Reads the policy record (contract data, not a claimant document)."""
    res = AgentResult(agent="policy")
    p = claim.policy
    if not p:
        return res
    pid = p.get("policy_id") or "unknown"
    ref = f"policies.json#{pid}"
    cov = [c for c in (p.get("coverage") or []) if c]
    res.evidences.append(Evidence(
        evidence_id="ev-policy-coverage", source_type="contract", source_ref=f"{ref}/coverage",
        claim=f"La police {pid} couvre : {', '.join(cov) if cov else 'aucune garantie listee'}.",
        confidence=1.0, attributes={"kind": "policy_coverage", "policy_id": pid, "coverage": cov},
        produced_by="policy"))
    if p.get("effective_from") or p.get("effective_to"):
        res.evidences.append(Evidence(
            evidence_id="ev-policy-period", source_type="contract", source_ref=f"{ref}/effective",
            claim=f"La police {pid} est effective du {p.get('effective_from')} au {p.get('effective_to')}.",
            confidence=1.0, attributes={"kind": "policy_period", "from": p.get("effective_from"),
                                        "to": p.get("effective_to")}, produced_by="policy"))
    if p.get("deductible_eur") is not None:
        res.evidences.append(Evidence(
            evidence_id="ev-policy-deductible", source_type="contract", source_ref=f"{ref}/deductible_eur",
            claim=f"La franchise de la police {pid} est de {float(p['deductible_eur']):.0f} EUR.",
            confidence=1.0, attributes={"kind": "policy_deductible", "amount_eur": float(p["deductible_eur"])},
            produced_by="policy"))
    return res
