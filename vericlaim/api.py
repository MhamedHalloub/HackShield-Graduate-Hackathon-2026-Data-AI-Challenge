"""FastAPI service:  uvicorn vericlaim.api:app --port 8000

POST /claims/run   multipart: claim (json file) + attachments (files) -> decision file
GET  /health
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from .contract import ClauseIndex
from .ingest import load_claims, load_policies
from .orchestrator import Options, run

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="VeriClaim - team 42", version="0.1.0")
INDEX = ClauseIndex.from_markdown()
POLICIES = ROOT / "data" / "synthetic-dataset" / "policies.json"


@app.get("/health")
def health():
    return {"status": "ok", "clauses": sorted(INDEX.clauses)}


@app.post("/claims/run")
async def run_claim(claim: UploadFile = File(...), attachments: list[UploadFile] = File(default=[]),
                    arbiter: str = "rules"):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            data = json.loads(await claim.read())
        except json.JSONDecodeError as exc:
            raise HTTPException(422, f"invalid_input: claim is not JSON ({exc})")
        for f in attachments:  # files referenced by name in the claim
            (tmp / Path(f.filename).name).write_bytes(await f.read())
        if isinstance(data, dict):
            data["attachments"] = [Path(a if isinstance(a, str) else a.get("path", "")).name
                                   for a in data.get("attachments", [])]
        (tmp / "claim.json").write_text(json.dumps(data), encoding="utf-8")
        (tmp / "policies.json").write_text(json.dumps(list(load_policies(POLICIES).values())), encoding="utf-8")
        return [run(c, INDEX, Options(arbiter=arbiter)).to_dict() for c in load_claims(tmp / "claim.json")]
