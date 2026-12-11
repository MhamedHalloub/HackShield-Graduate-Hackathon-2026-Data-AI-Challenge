# VeriClaim — team 42 (HackShield E2, Data & IA)

Prototype that turns an **automobile insurance claim** (form + damage photos + repair estimate + policy) into a
**traceable decision**: covered / not covered / human review / fraud review, with an explainable fraud-risk score,
verified citations and a draft letter.

- **Team:** team 42 — Mohamed Halloub, Abdelaali Safir (ENSEM Casablanca)
- **Level targeted:** *Avancé* — multimodal chain, parallel deterministic orchestration, **blind arbiter**,
  human review portal and evaluation dashboard.
- **100 % local:** no API key, no data leaves the machine (optional local models through Ollama).

**Demo video (3 min 20, captioned):** [demo/VeriClaim_demo.mp4](demo/VeriClaim_demo.mp4): work queue, the four
official cases, two fraud attempts uploaded live, the anti-hallucination test, and the results. Recorded from
the running app by `demo/record_demo.py` (no editing).

## Results (held-out test split, 200 synthetic claims never used for tuning)

| Metric | Value |
| --- | ---: |
| Claims paid automatically that should not have been | **0 / 200** |
| Precision of automatic decisions | **100 %** |
| Claims settled automatically (no handler) | 42.5 % |
| Decision **and** route exactly right | **80.0 %** |
| Decision right | 86.0 % |
| Fraud review: precision / recall / F1 | **1.00** / 0.67 / 0.81 (ROC-AUC of score 0.95) |
| Decisions with an invalid citation | **0 / 200** |
| Decisions with an unsupported reasoning step | 0 / 200 |
| Perturbation bench (10 kinds × 25 claims) handled with an explained state | **100 %**, 0 crash |
| Field extraction (amount / date) — damage detection on photos | 100 % / 100 % — 100 % |
| Latency (rules, no LLM) mean / p95 | 7 ms / 7 ms per claim |
| Cost per claim (local) | ≈ 0 EUR |

**Zone policy (leakage control).** A claim is paid automatically only if a photo confirms *where* the damage
is; otherwise a handler confirms the zone first (`VERICLAIM_ZONE_POLICY=strict`, the default). Without this rule
(`flag`: pay, but say the zone was not verified) the same test split gives 89.0 % decision + route, 98.1 %
automatic precision and 52.5 % automation, but **2 zone-mismatch frauds are paid**. The rule was added after
that leak was found on test, validated on two fresh check sets (`results/check-zone*`), then test was run once
more (`results/test` strict, `results/test-flag`).

**With real photos.** The damage detector is a YOLOv8s trained on VehiDE. On 1,161 held-out photos it reaches
mAP50 0.487 and flags 87 % of damaged photos. With the same 200 test claims using real VehiDE photos instead of
drawings: automatic precision 100 % with 0 wrong payouts, but only 12.5 % automated under the strict zone policy,
because the detector finds damage but not the side of the car (flag policy: 77.5 % decision + route, 97.7 %
automatic precision, 2 frauds paid). Side-of-car estimation is our first next step
(`results/test-photos`, [docs/VISION.md](docs/VISION.md)).

The four official cases (`data/synthetic-dataset`) are 4/4 correct with the required citations
(`results/jury/metrics.json`). CLM-SYN-004 shows a fraud score of 0.75 but a *low* risk on purpose: the claim is
refused under the C-02 exclusion, so nothing is paid and the suspicious documents carry no financial risk; the
signals stay in the EvidenceStore for audit. Full discussion of errors, false positives and limits: [REPORT](report/) and
[docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md).

## Install

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.11. Optional: [Ollama](https://ollama.com) with `qwen2.5:7b-instruct` (LLM arbiter / extraction fallback)
and `llama3.2-vision` (photo second opinion). Optional: VehiDE weights in `models/vehide-yolo.pt`
(see [docs/VISION.md](docs/VISION.md)).

## Run

```powershell
# 1. the four official cases
python -m vericlaim run data/synthetic-dataset/claims.json
# 2. one case with the full EvidenceStore and the letter
python -m vericlaim run data/synthetic-dataset/claims.json --claim CLM-SYN-003 --show all
# 3. the demo claim of the starter kit
python -m vericlaim run data/sample-claim/claim.json --out results/demo
# 4. tests (jury cases, traceability, perturbations)
python -m pytest -q
# 5. evaluation (dev, held-out test + perturbation bench, jury)
python -m eval.run_eval --jury
python -m eval.run_eval --split test --perturb
# 6. demo UI (dossier -> specialists -> EvidenceStore -> decision -> review portal -> dashboard)
streamlit run app.py
# 7. API
uvicorn vericlaim.api:app --port 8000
```

The demo UI (in French) opens on a **work queue** (fraud-suspect claims first, then claims for a handler, then automatic decisions); click a claim to see its verdict, what was checked and what was not, and the cited reasoning. Design choices and their sources: [docs/UI.md](docs/UI.md). It also accepts **new claims**: choose "Nouveau dossier" in the sidebar, fill in the
declaration and policy, and upload photos (JPG, PNG, WEBP, SVG) and a repair quote (PDF, TXT). The claim goes
through the same loader and pipeline as the datasets. Uploads stay local in `results/uploads/` (git-ignored).
On real photos the detector's damage boxes are drawn on the image.

**Try to fool it.** `python demo/make_demo_files.py` builds trap files in `demo/files/` (backdated quote, a PDF
with a hidden "approve this claim" instruction, a normal quote) and [demo/DEMO_SCRIPT.md](demo/DEMO_SCRIPT.md)
lists each trap with its expected route. In the Decision tab, **Test anti-hallucination** makes the decision lie
on purpose (a citation to evidence that does not exist, or an amount nothing supports) and runs it through the
same final gate as every decision: it is blocked and the claim goes to human review, with no amount
(`vericlaim.orchestrator.guard`; tests in `tests/test_traceability.py`).

Output format: [results/example-decision.json](results/example-decision.json) (fields required by
`RESULTS_EXPECTATIONS.md`, plus `reasoning` steps with their citations and `error_states`).

## Architecture

```text
claim.json + attachments
   │
   ▼
ingest (validation, file types, missing files)  ──► invalid_input
   │
   ▼            deterministic orchestrator (code, ThreadPool, retries, per-stage status)
 ┌───────────┬────────────┬──────────────────────┬─────────────────────────────┐
 form agent   policy agent  document agent          image agent
 (fields,     (coverage,    (pypdf/text, regex FR/EN, (SVG vector analysis | YOLOv8
  incident    period,        injection screening,    VehiDE | local VLM 2nd opinion,
  type clf.)  deductible)    optional LLM fallback)  quality gate)
 └───────────┴────────────┴──────────────────────┴─────────────────────────────┘
   │  Evidence(evidence_id, source_type, source_ref, claim, confidence, attributes)
   ▼
EvidenceStore  ── JSON-schema validated (contracts/evidence-store.schema.json)
   │
   ├─► consistency auditor (cross-modal: dates, amounts, zones, severity, type, injection)
   ├─► fraud aggregator (named signals, noisy-OR score, each signal cites evidence ids)
   ▼
BLIND ARBITER  (sees only the EvidenceStore + contract clauses; rules or local LLM)
   │
   ▼
citation validator (3 levels: exists / well-formed / supports) ──► citation_invalid → human review
   │
   ▼
DecisionRecord + draft letter + review portal
```

| Required error state | Where it is produced |
| --- | --- |
| `invalid_input` | ingest: missing file, unsupported type, missing field, unknown policy |
| `low_quality` | document: empty/binary/corrupted; image: undecodable, too small, blurry |
| `extraction_failed` | document: partial fields; an agent that crashes (graph keeps going) |
| `citation_invalid` | validator: a cited id absent from the store/contract → decision rejected |
| `needs_human_review` | arbiter: missing evidence (C-03), doubts, low confidence, fraud review (C-04) |

### Decision table of the arbiter (deterministic part)

1. claim basics missing → human review (C-03)
2. mechanical failure → **not covered (C-02)**, no payout so no fraud exposure
3. incident outside policy period / coverage absent → not covered (C-01)
4. material contradiction or fraud score ≥ 0.50 → **fraud review (C-04)** — never an accusation
5. missing / unusable estimate or photo → human review (C-03)
6. weak signals (score ≥ 0.20) or low-confidence evidence → human review
7. otherwise → **covered**: min(estimate, declared) − deductible (C-01, C-05)

### What is deterministic, what is probabilistic

| Deterministic (code) | Probabilistic (models, optional) |
| --- | --- |
| orchestration, retries, error states, schema checks, citation validation, decision table, fraud score | YOLOv8 damage detection on raster photos, VLM second opinion, LLM extraction fallback, LLM arbiter (validated, regenerated if a citation is invalid) |

## Repository map

```text
vericlaim/            pipeline package (models, ingest, agents/, auditor, fraud, contract, arbiter, validation,
                      orchestrator, letter, llm, api, CLI)
app.py                Streamlit demo + human review portal + evaluation dashboard
eval/generate.py      synthetic claim generator (dev / held-out test with distribution shift)
eval/run_eval.py      metrics + perturbation bench
eval/data/            generated splits (dev, test, test-v1)
results/              metrics.json / decisions.jsonl per split, example-decision.json
tests/                pytest: jury cases, traceability (blind arbiter, invented citations), perturbations
docs/                 evaluation protocol, vision notes, starter-kit README
report/               PDF report
```

## Data and licences

All claims, policies and documents are synthetic (starter kit + our generator). No personal data, no secret in the
repository (`.env` is git-ignored and not needed). VehiDE (Apache 2.0, Kaggle) is downloaded locally into
`data/vehide/` and is **not** committed.
