"""Validators: EvidenceStore schema + three-level citation check.

Level 1 - existence : every ``ev-*`` id exists in the EvidenceStore and every
                      ``C-*`` id exists in the contract.
Level 2 - form      : ids are well-formed; each reasoning step cites something;
                      every decision cites at least one clause and one evidence.
Level 3 - support   : numbers (amounts, dates) stated in a reasoning step are
                      present in the evidences it cites (or derived from them:
                      a difference/min), and each cited clause is retrieved by
                      the contract search for that topic.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import jsonschema

from .contract import ClauseIndex
from .models import DecisionRecord, EvidenceStore

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "contracts" / "evidence-store.schema.json").read_text(encoding="utf-8"))
EV_RE = re.compile(r"^ev-[a-z0-9-]+$")
CL_RE = re.compile(r"^C-\d+$")


def store_schema_errors(store: EvidenceStore) -> list[str]:
    payload = json.loads(store.model_dump_json())
    v = jsonschema.Draft202012Validator(SCHEMA)
    return [f"{'/'.join(map(str, e.path))}: {e.message}" for e in v.iter_errors(payload)]


def _numbers(text: str) -> set[float]:
    out = set()
    # dates first, then numbers with a space as thousands separator ("12 345", "1 850,00"), then plain numbers
    for m in re.findall(r"\d{4}-\d{2}-\d{2}|(?<![\d.,])\d{1,3}(?:[   ]\d{3})+(?![\d])(?:[.,]\d+)?|\d+(?:[.,]\d+)?", text):
        if "-" in m:
            out.add(m)  # dates kept as strings
        else:
            out.add(float(re.sub(r"[   ]", "", m).replace(",", ".")))
    return out


def _evidence_numbers(store: EvidenceStore, ids: list[str]) -> set:
    vals: set = set()
    for i in ids:
        e = store.get(i)
        if not e:
            continue
        vals |= _numbers(e.claim)
        for v in e.attributes.values():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals.add(float(v))
            elif isinstance(v, str):
                vals |= _numbers(v)
    nums = [v for v in vals if isinstance(v, float)]
    vals |= {abs(a - b) for a in nums for b in nums}  # derived: amount - deductible
    return vals


def check_decision(rec: DecisionRecord, store: EvidenceStore, index: ClauseIndex,
                   retrieval: list[dict] | None = None, support: bool = True) -> list[str]:
    errors: list[str] = []
    ids = store.ids()
    for c in rec.citations:
        if EV_RE.match(c):
            if c not in ids:
                errors.append(f"citation_invalid: evidence '{c}' not in EvidenceStore")
        elif CL_RE.match(c):
            if c not in index:
                errors.append(f"citation_invalid: clause '{c}' not in contract")
        else:
            errors.append(f"citation_invalid: malformed id '{c}'")
    step_cites = {c for s in rec.reasoning for c in s.citations}
    if set(rec.citations) != step_cites:
        errors.append("citation_invalid: decision citations differ from reasoning citations")
    if not any(CL_RE.match(c) for c in rec.citations):
        errors.append("citation_invalid: no contract clause cited")
    if not any(EV_RE.match(c) for c in rec.citations):
        errors.append("citation_invalid: no evidence cited")
    for s in rec.reasoning:
        if not s.citations:
            errors.append(f"citation_invalid: uncited statement '{s.statement[:60]}'")
    if support:
        for s in rec.reasoning:
            ev = [c for c in s.citations if EV_RE.match(c)]
            if ev:
                allowed, src = _evidence_numbers(store, ev), ev
            else:  # a step that cites only clauses may only repeat numbers written in those clauses
                cl = [index.get(c) for c in s.citations if c in index]
                allowed, src = set().union(*[_numbers(f"{c.title} {c.text}") for c in cl if c]), s.citations
            stated = {n for n in _numbers(s.statement) if not (isinstance(n, float) and n < 10)}
            unsupported = [n for n in stated if n not in allowed]
            if unsupported:
                errors.append(f"unsupported: step '{s.statement[:50]}...' states {unsupported} not found in {src}")
        if rec.eligible_amount_eur:  # the amount paid must be the one the reasoning derives
            derived = set().union(*[_numbers(s.statement) for s in rec.reasoning]) if rec.reasoning else set()
            if float(rec.eligible_amount_eur) not in derived:
                errors.append(f"unsupported: eligible amount {rec.eligible_amount_eur} appears in no reasoning step")
        for r in retrieval or []:
            if not r["retrieved"]:
                errors.append(f"unsupported: clause {r['expected']} not retrieved for topic '{r['query']}'")
    return errors
