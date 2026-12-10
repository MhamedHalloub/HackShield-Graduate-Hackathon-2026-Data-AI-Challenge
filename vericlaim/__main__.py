"""CLI.

    python -m vericlaim run data/synthetic-dataset/claims.json
    python -m vericlaim run data/sample-claim/claim.json --out results/demo
    python -m vericlaim run data/synthetic-dataset/claims.json --claim CLM-SYN-003 --show store
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .contract import ClauseIndex
from .ingest import load_claims
from .orchestrator import Options, run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="vericlaim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process one claim file (single claim or list)")
    r.add_argument("path", type=Path)
    r.add_argument("--claim", help="only this claim_id")
    r.add_argument("--policies", type=Path)
    r.add_argument("--arbiter", choices=["rules", "llm"], default="rules")
    r.add_argument("--vlm", action="store_true", help="vision LLM second opinion on photos (Ollama)")
    r.add_argument("--llm-extraction", action="store_true", help="LLM fallback for document fields (Ollama)")
    r.add_argument("--show", choices=["decision", "store", "letter", "all"], default="decision")
    r.add_argument("--out", type=Path, help="write one JSON per claim in this folder")
    a = ap.parse_args(argv)

    sys.stdout.reconfigure(encoding="utf-8")
    opts = Options(arbiter=a.arbiter, use_vlm=a.vlm, use_llm_extraction=a.llm_extraction)
    index = ClauseIndex.from_markdown()
    for claim in load_claims(a.path, a.policies):
        if a.claim and claim.claim_id != a.claim:
            continue
        res = run(claim, index, opts)
        d = res.to_dict()
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / f"{claim.claim_id}.json").write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        dec = res.decision
        print(f"\n=== {dec.claim_id}: {dec.decision} / {dec.route}  fraud={dec.fraud_score:.2f} ({dec.fraud_risk})"
              f"  eligible={dec.eligible_amount_eur}  conf={dec.confidence}  {res.latency_s * 1000:.0f} ms")
        if a.show in ("decision", "all"):
            for s in dec.reasoning:
                print(f"  - {s.statement}  [{', '.join(s.citations)}]")
            if dec.error_states:
                print("  states:", ", ".join(e.value for e in dec.error_states))
            if res.validation_errors:
                print("  validation:", res.validation_errors)
        if a.show in ("store", "all"):
            print(json.dumps(d["evidence_store"], indent=1, ensure_ascii=False))
        if a.show in ("letter", "all"):
            print(res.letter)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
