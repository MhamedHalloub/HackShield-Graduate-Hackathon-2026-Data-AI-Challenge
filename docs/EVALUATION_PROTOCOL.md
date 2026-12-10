# Evaluation protocol — team 42

## Data splits

| Split | Size | Seed | Use |
| --- | ---: | ---: | --- |
| `jury` (`data/synthetic-dataset`) | 4 | — | official cases, regression tests |
| `dev` (`eval/data/dev`) | 120 | 7 | **only** split used to set weights and thresholds |
| `test-v1` (`eval/data/test-v1`) | 200 | 2026 | first held-out run; its error analysis revealed a negation bug |
| `test` (`eval/data/test`) | 200 | 4242 | **final held-out split**, generated after the fix, with wording never seen during development |

The test generator adds a distribution shift on purpose: English and French wording, `DD/MM/YYYY` dates,
`1 850,00 EUR` amounts, real PDF estimates (reportlab), 25 % of photos without an annotation layer, 35 % of claims
without a declared incident type (must be classified from the description) and, for `test`, a bank of paraphrases
written before any run (`HOLDOUT_SIDE`, `HOLDOUT_MECH` in `eval/generate.py`).

## Scenarios and labels

13 scenarios, each with an expected decision, route, fraud label and required clauses (`labels.json`):
clean covered claims, covered claims with legitimate noise (late declaration, ±20–40 % amount gap, recent policy),
missing estimate, photos without damage, unreadable document, estimate dated before the incident, inflated amount,
zone mismatch photo/estimate, *subtle fraud* (only weak signals — deliberately hard), mechanical failure (exclusion),
no collision coverage, incident out of policy period, prompt injection in a document.

## Metrics

- decision, route and decision+route accuracy, routing confusion matrix, precision/recall per route;
- review rate vs. expected review rate;
- fraud precision / recall / F1, confusion matrix, ROC-AUC of the score, score distribution per class;
- citations: invalid citations (must be 0), unsupported reasoning steps, recall of required clauses,
  exact eligible amount;
- extraction vs. ground truth: estimate amount, estimate date, damage present on photo, incident type
  (all claims and classified-only claims);
- operations: latency mean / p95, model calls, regenerations, estimated cost, status of every stage;
- perturbation bench: 10 perturbations × 25 clean claims of the test split; a run is *handled* when it leaves the
  automatic route **and** reports why (error state, agent issue or fraud signal).

## Protocol rules we followed

1. Weights and thresholds were tuned on `dev` only (two changes: left/right zone logic, medium threshold 0.25→0.20).
2. `test-v1` was evaluated once. Its errors showed a generic defect (negation: "engine failure *without a
   collision*" classified as collision). We fixed the defect, archived `test-v1` and its results, then generated a
   new test split with a new seed and new paraphrases, evaluated once → `results/test`.
3. The LLM variants (arbiter, extraction) are reported as ablations on the same `test` split without any tuning.

## Reproduce

```powershell
python -m eval.generate --split dev --n 120 --seed 7
python -m eval.generate --split test --n 200 --seed 4242
python -m eval.run_eval --split dev
python -m eval.run_eval --split test --perturb
python -m eval.run_eval --jury
```
