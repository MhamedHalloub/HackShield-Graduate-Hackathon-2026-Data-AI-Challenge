"""Ingestion: load a claim file, normalise its format and validate it.

Two input formats exist in the starter kit:
* ``data/sample-claim/claim.json``: one claim with an embedded policy;
* ``data/synthetic-dataset/claims.json``: a list of claims referencing
  ``policies.json``.
Both are normalised into ``ClaimFile``. Validation failures are returned as
``invalid_input`` issues instead of exceptions so the graph always completes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import AgentIssue, ErrorState

SUPPORTED = {
    ".svg": "image", ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image",
    ".pdf": "pdf", ".txt": "pdf",  # .txt stands in for a scanned document (see DATASETS.md)
    ".wav": "audio", ".mp3": "audio",
}


@dataclass
class Attachment:
    path: Path
    kind: str  # image | pdf | audio | unknown
    ref: str  # path as written in the claim (stable id for citations)


@dataclass
class ClaimFile:
    claim_id: str
    form: dict[str, Any]
    policy: dict[str, Any] | None
    attachments: list[Attachment]
    issues: list[AgentIssue] = field(default_factory=list)


def _kind_for(path: str, declared: str | None) -> str:
    ext = Path(path).suffix.lower()
    return SUPPORTED.get(ext, declared or "unknown")


def load_policies(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {p["policy_id"]: p for p in json.loads(path.read_text(encoding="utf-8"))}


def normalise(raw: dict[str, Any], base_dir: Path, policies: dict[str, dict[str, Any]]) -> ClaimFile:
    issues: list[AgentIssue] = []
    claim_id = str(raw.get("claim_id") or "UNKNOWN")
    incident = dict(raw.get("incident") or {})
    form = {
        "claim_id": claim_id,
        "declared_at": raw.get("declared_at"),
        "incident_date": incident.get("date"),
        "incident_type": incident.get("type"),
        "description": incident.get("description"),
        "location": incident.get("location"),
        "estimated_amount_eur": raw.get("estimated_amount_eur", incident.get("estimated_amount_eur")),
        "reported_by": raw.get("reported_by"),
    }

    # policy: referenced (synthetic dataset) or embedded (sample claim)
    policy = None
    pol = raw.get("policy")
    policy_id = raw.get("policy_id") or (pol or {}).get("policy_id")
    if policy_id and policy_id in policies:
        policy = dict(policies[policy_id])
    elif isinstance(pol, dict):
        cov = pol.get("coverage")
        policy = {
            "policy_id": pol.get("policy_id"),
            "coverage": cov if isinstance(cov, list) else [_norm_coverage(cov)],
            "deductible_eur": pol.get("deductible_eur"),
            "effective_from": pol.get("effective_from"),
            "effective_to": pol.get("effective_to"),
        }
    form["policy_id"] = policy_id

    attachments: list[Attachment] = []
    for a in raw.get("attachments") or []:
        p, declared = (a, None) if isinstance(a, str) else (a.get("path", ""), a.get("type"))
        full = (base_dir / p).resolve()
        att = Attachment(path=full, kind=_kind_for(p, declared), ref=Path(p).name)
        if att.kind == "unknown":
            issues.append(AgentIssue(agent="ingest", state=ErrorState.INVALID_INPUT,
                                     message=f"unsupported file type: {Path(p).suffix}", source_ref=att.ref))
            continue
        if not full.exists():
            issues.append(AgentIssue(agent="ingest", state=ErrorState.INVALID_INPUT,
                                     message="attachment listed in the claim is missing", source_ref=att.ref))
            continue
        attachments.append(att)

    for key in ("incident_date", "description"):
        if not form.get(key):
            issues.append(AgentIssue(agent="ingest", state=ErrorState.INVALID_INPUT,
                                     message=f"required form field missing: {key}"))
    if policy is None:
        issues.append(AgentIssue(agent="ingest", state=ErrorState.INVALID_INPUT,
                                 message=f"policy not found: {policy_id}"))
    return ClaimFile(claim_id=claim_id, form=form, policy=policy, attachments=attachments, issues=issues)


def _norm_coverage(label: Any) -> str:
    s = str(label or "").lower()
    if "collision" in s:
        return "collision_damage"
    return s.replace(" ", "_")


def load_claims(path: Path, policies_path: Path | None = None) -> list[ClaimFile]:
    """Load one claim file (dict) or a list of claims."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if policies_path is None:
        candidate = path.parent / "policies.json"
        policies_path = candidate if candidate.exists() else None
    policies = load_policies(policies_path) if policies_path else {}
    items = data if isinstance(data, list) else [data]
    return [normalise(item, path.parent, policies) for item in items]
