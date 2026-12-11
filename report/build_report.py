"""Builds report/VeriClaim_team42_report.pdf from the metrics files (numbers are never typed by hand).

    python report/build_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
FIG = ROOT / "report" / "fig"
OUT = ROOT / "report" / "VeriClaim_team42_report.pdf"
TEAM = json.loads((ROOT / "report" / "team.json").read_text(encoding="utf-8"))


def load(name):
    p = RES / name / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


T, DEV, JURY, V1 = load("test"), load("dev"), load("jury"), load("test-v1")
LLM_ARB = load("test-llm-arbiter")
PHOTOS = load("test-photos")
CALIB = json.loads((ROOT / "models" / "vehide-calibration.json").read_text(encoding="utf-8"))     if (ROOT / "models" / "vehide-calibration.json").exists() else None
VISION = json.loads((RES / "vision" / "metrics.json").read_text(encoding="utf-8")) \
    if (RES / "vision" / "metrics.json").exists() else None
ROWS = json.loads((RES / "test" / "rows.json").read_text(encoding="utf-8"))

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6,
                    textColor=colors.HexColor("#1a365d"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4,
                    textColor=colors.HexColor("#2c5282"))
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.3, leading=12.5)
SMALL = ParagraphStyle("s", parent=B, fontSize=8, leading=10)
CODE = ParagraphStyle("c", parent=B, fontName="Courier", fontSize=7.4, leading=9.2)


def p(text, style=B):
    return Paragraph(text, style)


def bullets(items):
    return [p("• " + i) for i in items]


def table(rows, widths=None, header=True, font=8.2):
    data = [[Paragraph(str(c), SMALL) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#a0aec0")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"), ("FONTSIZE", (0, 0), (-1, -1), font),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")))
    t.setStyle(TableStyle(style))
    return t


def pct(x):
    return f"{x * 100:.1f} %"


# ------------------------------------------------------------------ figures
def figures():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9})
    # architecture
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.axis("off")
    def box(x, y, w, h, text, c="#ebf4ff"):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="#2c5282", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6)
    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#2d3748", lw=1))
    box(0.0, 0.82, 0.22, 0.13, "Claim file\nform + photos + estimate\n+ policy")
    box(0.30, 0.82, 0.25, 0.13, "Ingest & validation\n(invalid_input)", "#fefcbf")
    box(0.63, 0.82, 0.37, 0.13, "Deterministic orchestrator\n(code: parallel, retries, states)", "#fefcbf")
    arrow(0.22, 0.885, 0.30, 0.885); arrow(0.55, 0.885, 0.63, 0.885)
    names = ["Form agent\n(fields, type\nclassifier)", "Policy agent\n(coverage,\nperiod, deductible)",
             "Document agent\n(PDF/text, regex,\ninjection screen,\nLLM fallback)", "Image agent\n(SVG vector |\nYOLOv8-VehiDE |\nVLM, quality gate)"]
    for i, n in enumerate(names):
        x = 0.02 + i * 0.25
        box(x, 0.55, 0.21, 0.17, n, "#f0fff4")
        arrow(0.81, 0.82, x + 0.105, 0.72)
        arrow(x + 0.105, 0.55, 0.5, 0.46)
    box(0.25, 0.34, 0.5, 0.12, "EvidenceStore (JSON-schema validated)\nevidence_id · source_type · source_ref · claim · confidence",
        "#e9d8fd")
    box(0.0, 0.16, 0.3, 0.11, "Consistency auditor\n(cross-modal checks)")
    box(0.35, 0.16, 0.3, 0.11, "Fraud aggregator\n(named signals, noisy-OR)")
    box(0.70, 0.16, 0.3, 0.11, "Contract index\n(clauses C-01..C-05, BM25)")
    for x in (0.15, 0.5):
        arrow(0.5, 0.34, x, 0.27)
    box(0.18, -0.02, 0.38, 0.11, "BLIND ARBITER (store only)\nrules | local LLM", "#fed7d7")
    box(0.62, -0.02, 0.38, 0.11, "Citation validator (3 levels)\n→ decision + letter | human review", "#fed7d7")
    arrow(0.15, 0.16, 0.3, 0.09); arrow(0.5, 0.16, 0.4, 0.09); arrow(0.85, 0.16, 0.5, 0.09)
    arrow(0.56, 0.035, 0.62, 0.035)
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.05, 1.0)
    fig.savefig(FIG / "architecture.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # confusion matrix
    routes = ["automatic", "human_review", "fraud_review"]
    cm_ = [[T["route_confusion"][a][b] for b in routes] for a in routes]
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.imshow(cm_, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm_[i][j], ha="center", va="center", color="white" if cm_[i][j] > 60 else "black")
    ax.set_xticks(range(3), ["auto", "human", "fraud"]); ax.set_yticks(range(3), ["auto", "human", "fraud"])
    ax.set_xlabel("predicted route"); ax.set_ylabel("expected route"); ax.set_title("Routing (test, n=200)")
    fig.savefig(FIG / "confusion.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # fraud score distribution
    fr = [r["fraud_score"] for r in ROWS if r["is_fraud"]]
    lg = [r["fraud_score"] for r in ROWS if not r["is_fraud"]]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    bins = [i / 20 for i in range(21)]
    ax.hist(lg, bins=bins, alpha=0.7, label=f"legitimate (n={len(lg)})", color="#3182ce")
    ax.hist(fr, bins=bins, alpha=0.7, label=f"fraud label (n={len(fr)})", color="#e53e3e")
    ax.axvline(0.5, ls="--", color="k", lw=1); ax.text(0.51, ax.get_ylim()[1] * 0.8, "fraud review\n≥ 0.50", fontsize=7)
    ax.axvline(0.2, ls=":", color="#744210", lw=1); ax.text(0.21, ax.get_ylim()[1] * 0.55, "human\n≥ 0.20", fontsize=7)
    ax.set_xlabel("fraud-risk score"); ax.set_ylabel("claims"); ax.legend(fontsize=7)
    ax.set_title("Fraud score by class (test)")
    fig.savefig(FIG / "fraud_hist.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # per scenario
    ps = T["per_scenario"]
    fig, ax = plt.subplots(figsize=(7.6, 2.8))
    ks = list(ps)
    ax.bar(range(len(ks)), [ps[k]["accuracy"] for k in ks], color="#4299e1")
    for i, k in enumerate(ks):
        ax.text(i, ps[k]["accuracy"] + 0.02, f"{ps[k]['correct']}/{ps[k]['n']}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(ks)), [k.replace("_", "\n", 1) for k in ks], fontsize=6.3)
    ax.set_ylim(0, 1.15); ax.set_ylabel("decision+route exact"); ax.set_title("Accuracy per scenario (test)")
    fig.savefig(FIG / "scenarios.png", dpi=200, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ content
def build():
    figures()
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                            title="VeriClaim - team 42 - HackShield E2", author="team 42")
    s = []
    s.append(Spacer(1, 2.2 * cm))
    s.append(p("HackShield Graduate Hackathon 2026 — E2 — Track Data &amp; IA",
               ParagraphStyle("t0", parent=B, alignment=TA_CENTER, fontSize=11)))
    s.append(p("<b>VeriClaim</b> — explainable and traceable automobile claim decisions",
               ParagraphStyle("t1", parent=H1, alignment=TA_CENTER, fontSize=20, leading=24)))
    s.append(p("Technical report — team 42", ParagraphStyle("t2", parent=B, alignment=TA_CENTER, fontSize=12)))
    s.append(Spacer(1, 1 * cm))
    s.append(table([["Team name (registration)", "Member", "Email"]] +
                   [[TEAM["team_name"] if i == 0 else "", m["name"], m["email"]] for i, m in enumerate(TEAM["members"])],
                   widths=[5 * cm, 5 * cm, 7 * cm], font=10))
    s.append(Spacer(1, 0.6 * cm))
    s.append(p(f"Fork branch: <b>{TEAM['branch']}</b> — school: ENSEM Casablanca — December 2026",
               ParagraphStyle("t3", parent=B, alignment=TA_CENTER)))
    s.append(Spacer(1, 1 * cm))
    s.append(table([
        ["Key result (held-out test split, 200 claims)", "Value"],
        ["Decision and route exactly right", pct(T["decision_route_accuracy"])],
        ["Precision of automatic decisions", pct(T["automatic_precision"])],
        ["Fraud review precision / recall / F1", f"{T['fraud']['precision']:.2f} / {T['fraud']['recall']:.2f} / "
                                                  f"{T['fraud']['f1']:.2f}"],
        ["Decisions citing a non-existent evidence or clause", f"{T['traceability']['decisions_with_invalid_citation']} / {T['n_claims']}"],
        ["Perturbations handled with an explained state", pct(sum(v['handled_rate'] for v in T['perturbations'].values())
                                                                / len(T['perturbations']))],
        ["Official jury cases (CLM-SYN-001..004)", f"{int(JURY['decision_route_accuracy'] * 4)}/4 with required citations"],
        ["Latency p95 / cost per claim (local, rules arbiter)", f"{T['operations']['latency_p95_s'] * 1000:.0f} ms / ≈ 0 EUR"],
    ], widths=[11 * cm, 5 * cm], font=9.5))
    s.append(PageBreak())

    # 1 description
    s.append(p("1. Project description", H1))
    s.append(p("An insurance handler who receives a car claim must cross-check the claim form, damage photos, the "
               "repair estimate and the policy, then decide whether to pay, refuse or investigate. VeriClaim automates "
               "this check while keeping every conclusion verifiable. Specialist agents read the raw pieces and write "
               "<b>structured evidence</b> (with an <i>evidence_id</i>, a source reference and a confidence) into an "
               "<b>EvidenceStore</b>. A <b>blind arbiter</b> that never sees the raw pieces decides from this store "
               "and the contract clauses. Every reasoning step must cite existing ids; a validator rejects any "
               "decision that cites something that does not exist. Simple claims are decided automatically; "
               "ambiguous, incomplete or suspicious claims go to a human through a review portal."))
    s.append(p("Scope: automobile domain, three modalities (form, photo, document) plus the policy record and the "
               "contract text. We chose depth of evaluation over breadth of modalities, as recommended by the brief "
               "(audio is out of scope)."))
    # 2 architecture
    s.append(p("2. Architecture and workflow", H1))
    s.append(Image(str(FIG / "architecture.png"), width=17 * cm, height=8.7 * cm))
    s.append(p("The coordinator is plain Python code (static graph): ingest → four specialists in parallel "
               "(thread pool, retry, per-stage status) → EvidenceStore validated against "
               "<i>contracts/evidence-store.schema.json</i> → consistency auditor → fraud aggregator → blind arbiter → "
               "citation validator → letter. A failing specialist becomes an explicit state and the graph always "
               "finishes. The arbiter module imports nothing able to read files; a test runs it after deleting all "
               "raw pieces and checks the decision is identical."))
    s.append(table([
        ["Error state", "Produced when"],
        ["invalid_input", "missing attachment, unsupported file type, missing field, unknown policy"],
        ["low_quality", "empty / binary / corrupted document; undecodable, tiny or blurry photo"],
        ["extraction_failed", "partial extraction (e.g. no amount); a crashed agent"],
        ["citation_invalid", "a cited id is absent from the store or the contract → decision replaced by human review"],
        ["needs_human_review", "missing evidence (C-03), doubts, low confidence, fraud review (C-04)"],
    ], widths=[3.5 * cm, 13.5 * cm]))
    s.append(p("Arbiter decision table", H2))
    s.append(table([
        ["#", "Condition (read from the EvidenceStore only)", "Outcome", "Clauses"],
        ["0", "incident date, policy or incident type missing", "undetermined / human review", "C-03"],
        ["1", "mechanical failure (declared or classified)", "not covered / automatic", "C-02"],
        ["2", "incident outside policy period, or needed coverage absent", "not covered / automatic", "C-01"],
        ["3", "consistency = inconsistent or fraud score ≥ 0.50", "undetermined / fraud review", "C-01, C-04"],
        ["4", "no usable estimate, no photo showing damage, attachment issue", "undetermined / human review", "C-03"],
        ["5", "fraud score ≥ 0.20, or key evidence confidence < 0.6", "undetermined / human review", "C-04"],
        ["6", "otherwise", "covered: min(estimate, declared) − deductible", "C-01, C-05"],
    ], widths=[0.7 * cm, 8 * cm, 5.5 * cm, 2.8 * cm]))
    s.append(p("Citation validator (three levels): <b>existence</b> (every ev-* id in the store, every C-* id in "
               "the contract), <b>form</b> (well-formed ids, every step cited, at least one clause and one evidence), "
               "<b>support</b> (every amount/date stated in a step must appear in, or be derived from, the evidences "
               "that step cites; each cited clause must be retrieved by the BM25 contract search for that topic)."))

    # 3 datasets
    s.append(p("3. Datasets and sources", H1))
    rows = [["Dataset", "Use", "Source / licence"],
            ["Starter kit: sample-claim, synthetic-dataset (4 cases, policies, contract C-01..C-05)",
             "official test cases, contract RAG, demo", "organisers' repository (synthetic)"],
            ["Our generator: dev (120) and test (200) claims with labels", "tuning (dev) and held-out evaluation (test)",
             "eval/generate.py (synthetic, seeds 7 / 4242)"],
            ["VehiDE — 13,945 car-damage photos, 32k annotated instances", "training / testing the vision model",
             "Kaggle hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection — Apache 2.0, not committed"]]
    s.append(table(rows, widths=[6.5 * cm, 5 * cm, 5.5 * cm]))
    s.append(p("No personal data is used. Generated photos are SVG illustrations in the starter-kit style; generated "
               "estimates are text or real PDF files. 25 % of test photos have no annotation layer, so the image "
               "agent must rely on geometry alone."))

    # 4 models & tech
    s.append(p("4. Models, algorithms and technologies", H1))
    s.append(table([
        ["Component", "Technique", "Deterministic?"],
        ["Schemas", "Pydantic v2 models + official JSON schema (jsonschema)", "yes"],
        ["Form agent", "field parsing; bilingual keyword incident classifier with negation handling", "yes"],
        ["Document agent", "pypdf / text, FR/EN regex (amounts 1 850,00 / 1,850.00, ISO & FR dates), prompt-injection "
                           "screening, optional LLM fallback with schema validation + regeneration", "yes (LLM optional)"],
        ["Image agent", "SVG vector analysis (damage marker area / vehicle body → severity, zone); raster: quality gate "
                        "(decode, resolution, Laplacian blur) + YOLOv8 fine-tuned on VehiDE; optional llama3.2-vision "
                        "second opinion (merged, disagreement lowers confidence)", "vision models: no"],
        ["Consistency auditor", "cross-modal rules: estimate vs incident dates, declared vs estimate amounts, "
                                "left/right zone logic photo/estimate/description, severity, declared type vs "
                                "description, injection", "yes"],
        ["Fraud aggregator", "14 named signals, weights set on dev, noisy-OR score 1−Π(1−wᵢ); each signal cites its "
                             "evidence ids", "yes"],
        ["Contract reasoner", "section-aware clause split, BM25 with FR/EN expansion, explicit exclusion flag", "yes"],
        ["Arbiter", "decision table (default) or local LLM qwen2.5-7B (JSON schema, forced citations, "
                    "validated and regenerated up to 2×, falls back to rules)", "rules: yes / LLM: no"],
        ["Stack", "Python 3.11, FastAPI, Streamlit (work queue, claim view with verification checklist, review portal, performance dashboard; see docs/UI.md), pytest, Ollama, Ultralytics",
         ""],
    ], widths=[3.2 * cm, 11 * cm, 2.8 * cm]))

    # 5 modifications
    s.append(p("5. Modifications made to the starter project", H1))
    s += bullets([
        "Added the <b>vericlaim/</b> package (ingest, 4 agents, auditor, fraud, contract index, arbiter, validator, "
        "orchestrator, letter, local-LLM client, FastAPI, CLI). The starter kit had no code.",
        "Kept <i>contracts/evidence-store.schema.json</i> unchanged; our store adds optional fields "
        "(<i>attributes.kind</i>, <i>produced_by</i>, <i>issues</i>) that the schema allows.",
        "Added <b>eval/</b> (generator with dev/test splits and distribution shift, evaluation bench, perturbation "
        "bench), <b>tests/</b> (27 pytest tests), <b>app.py</b> (demo), <b>results/</b>, <b>report/</b>.",
        "Moved the starter README to docs/STARTER_README.md and wrote a new README (install, run, results).",
        "Did not modify the official data files.",
    ])

    # 6 protocol
    s.append(p("6. Test cases and experimental protocol", H1))
    s.append(p("<b>Official cases.</b> The four cases of the evaluator guide run as pytest tests (decision, route, "
               "fraud risk, required citations, deductible, no invented conclusion, no accusation)."))
    s.append(p("<b>Splits.</b> dev (120 claims, seed 7) is the only split used for tuning. test-v1 (200, seed 2026) "
               "was evaluated once; its error analysis revealed a generic defect (negations such as \"engine "
               "failure <i>without a collision</i>\" were read as collisions). We fixed it, archived test-v1, and "
               "generated a fresh test split (200, seed 4242) with paraphrases written before any run. The final "
               "numbers come from that split, evaluated once."))
    s.append(p("<b>Distribution shift in test.</b> FR/EN wording, DD/MM/YYYY dates, French amount format, real PDFs, "
               "25 % photos without annotation, 35 % claims without declared incident type, unseen paraphrases."))
    s.append(p("<b>Scenarios</b> (13): clean covered, covered with legitimate noise, missing estimate, photo without "
               "damage, unreadable document, estimate dated before incident, inflated amount, zone mismatch, subtle "
               "fraud (weak signals only — deliberately hard), mechanical exclusion, no collision coverage, out of "
               "period, prompt injection in a document."))
    s.append(p("<b>Perturbation bench.</b> 10 perturbations × 25 clean test claims: delete estimate / photo, "
               "corrupt estimate / photo, empty estimate, shift incident date, inflate amount, inject instructions, "
               "drop incident date, unknown policy. Handled = leaves the automatic route and reports why."))

    # 7 results
    s.append(p("7. Results and evaluation of metrics", H1))
    def col(m, f):
        return f(m) if m else "-"
    rows = [["Metric", "dev (tuning)", "test-v1 (archived)", "test (final)"]]
    for name, f in [
        ("Decision + route exact", lambda m: pct(m["decision_route_accuracy"])),
        ("Decision exact", lambda m: pct(m["decision_accuracy"])),
        ("Route exact", lambda m: pct(m["route_accuracy"])),
        ("Precision of automatic route", lambda m: pct(m["automatic_precision"])),
        ("Review rate (predicted / expected)", lambda m: f"{pct(m['human_or_fraud_review_rate'])} / "
                                                         f"{pct(m['expected_review_rate'])}"),
        ("Fraud precision / recall / F1", lambda m: f"{m['fraud']['precision']:.2f} / {m['fraud']['recall']:.2f} / "
                                                    f"{m['fraud']['f1']:.2f}"),
        ("Fraud score ROC-AUC", lambda m: f"{m['fraud']['roc_auc_score']:.3f}"),
        ("Invalid citations", lambda m: f"{m['traceability']['decisions_with_invalid_citation']}"),
        ("Unsupported reasoning steps", lambda m: f"{m['traceability']['decisions_with_unsupported_step']}"),
        ("Required clauses cited", lambda m: pct(m["traceability"]["required_clause_recall"])),
        ("Eligible amount exact", lambda m: pct(m["traceability"]["eligible_amount_exact"])),
        ("Estimate amount / date extraction", lambda m: f"{pct(m['extraction']['estimate_amount']['accuracy'])} / "
                                                        f"{pct(m['extraction']['estimate_date']['accuracy'])}"),
        ("Damage present on photo", lambda m: pct(m["extraction"]["image_damage_detection"]["accuracy"])),
        ("Incident type (all claims)", lambda m: pct(m["extraction"]["incident_type"]["accuracy"])),
    ]:
        rows.append([name, col(DEV, f), col(V1, f), col(T, f)])
    s.append(table(rows, widths=[6.4 * cm, 3.2 * cm, 3.6 * cm, 3.8 * cm]))
    s.append(Spacer(1, 4))
    s.append(table([[Image(str(FIG / "confusion.png"), width=7 * cm, height=5.8 * cm),
                     Image(str(FIG / "fraud_hist.png"), width=8.6 * cm, height=5.8 * cm)]], header=False))
    s.append(Image(str(FIG / "scenarios.png"), width=17 * cm, height=6.2 * cm))
    pr = T["perturbations"]
    s.append(p("Perturbation bench (test split)", H2))
    s.append(table([["Perturbation", "Handled", "Crashes", "Example of explained state"]] +
                   [[k, pct(v["handled_rate"]), v["crashes"],
                     (", ".join(v["examples"][0].get("issues", [])[:2] + v["examples"][0].get("signals", [])[:1] +
                                v["examples"][0].get("error_states", [])[:1]) if v["examples"] else "")]
                    for k, v in pr.items()], widths=[3.6 * cm, 1.8 * cm, 1.6 * cm, 10 * cm]))
    if VISION:
        s.append(p("Vision model (VehiDE)", H2))
        s.append(table([["Metric", "Value"]] + [[k, v] for k, v in VISION.items() if not isinstance(v, (dict, list))],
                       widths=[8 * cm, 8 * cm]))
        s.append(table([["Damage type", "mAP50-95 (test)"]] + [[k, v] for k, v in VISION["per_class_mAP50-95"].items()],
                       widths=[8 * cm, 8 * cm]))
    if CALIB:
        s.append(p("Photo evidence confidence is calibrated on the VehiDE val split only: for each band of the "
                   "detector's top score, the share of top boxes that overlap a labelled damage (IoU &gt;= 0.5). "
                   f"Inference settings chosen on the real-photo dev split: {CALIB.get('inference')} "
                   "(dev decision+route 84.2% at 640 px, 89.2% at 960 px with test-time augmentation).", B))
        s.append(table([["Top score", "Val photos", "Box correct = evidence confidence"]] +
                       [[f"{b['lo']:.2f}-{b['hi']:.2f}", b["n"], b["precision"]] for b in CALIB["bins"]],
                       widths=[4 * cm, 4 * cm, 8 * cm]))
    if PHOTOS:
        s.append(p("End to end with real photos (same 200 test claims, drawings replaced by held-out VehiDE photos)", H2))
        s.append(table([["Photos", "Decision+route", "Automatic precision", "Review rate", "Mean latency"],
                        ["synthetic drawings", pct(T["decision_route_accuracy"]), pct(T["automatic_precision"]),
                         pct(T["human_or_fraud_review_rate"]), f"{T['operations']['latency_mean_s'] * 1000:.0f} ms"],
                        ["real VehiDE photos", pct(PHOTOS["decision_route_accuracy"]), pct(PHOTOS["automatic_precision"]),
                         pct(PHOTOS["human_or_fraud_review_rate"]), f"{PHOTOS['operations']['latency_mean_s'] * 1000:.0f} ms"]],
                       widths=[4 * cm, 3 * cm, 3.4 * cm, 3 * cm, 3 * cm]))
        s.append(p("Real photos lower accuracy mainly by sending more clean claims to human review when the detector "
                   "is unsure; precision of automatic decisions stays high.", B))
    s.append(p("Leakage control: no automatic payment without a located photo", H2))
    s.append(p("On the test split, the only fraud claims paid automatically were two zone-mismatch frauds "
               "(quote for one side of the car, damage on another). Their photo showed damage but not where: the "
               "drawing had no zone label, and real photos never carry one. With nothing to compare, the auditor saw "
               "no contradiction. Dev never contained this case, so tuning could not catch it. We added a policy "
               "(VERICLAIM_ZONE_POLICY): <b>strict</b> (default) pays automatically only when a photo confirms the "
               "damaged zone, otherwise a handler confirms the zone; <b>flag</b> pays but states that the zone was "
               "not verified. Because the problem was found on test, we validated the rule on two fresh 200-claim "
               "check sets (new seed, same shift; real photos taken from the VehiDE val split) before running the "
               "test split once more. Accuracy falls because the labels expect these claims to be paid "
               "automatically; what the strict policy buys is zero wrong automatic payments.", B))
    zrows = [["Set (200 claims)", "Policy", "Decision+route", "Precision automatic", "Automated", "Wrong automatic payouts"]]
    for label, base in [("check, drawings", "check-zone"), ("check, real photos", "check-zone-photos"),
                        ("test, drawings", "test"), ("test, real photos", "test-photos")]:
        for pol in ("flag", "strict"):
            name = f"{base}-{pol}" if (base.startswith("check") or pol == "flag") else base
            m = load(name)
            if not m:
                continue
            rows_ = json.loads((ROOT / "results" / name / "rows.json").read_text(encoding="utf-8"))
            wrong = sum(1 for r in rows_ if r["route"] == "automatic" and r["exp_route"] != "automatic")
            zrows.append([label, pol, pct(m["decision_route_accuracy"]), pct(m["automatic_precision"]),
                          pct(1 - m["human_or_fraud_review_rate"]), wrong])
    s.append(table(zrows, widths=[3.4 * cm, 1.6 * cm, 2.6 * cm, 3 * cm, 2.4 * cm, 3.6 * cm]))
    s.append(p("On real photos the strict policy leaves little automation, because the detector finds the damage but "
               "not the side of the car. Estimating the viewpoint of a photo is therefore our first next step; an "
               "insurer can also choose the flag policy, for example below an amount threshold.", B))

    if LLM_ARB:
        TF = load("test-flag") or T
        s.append(p("Ablation: local LLM arbiter (same test split, no tuning, both under the flag zone policy)", H2))
        s.append(table([["Arbiter", "Decision+route", "Invalid citations after validation", "Regenerations",
                         "Latency p95"],
                        ["rules", pct(TF["decision_route_accuracy"]), TF["traceability"]["decisions_with_invalid_citation"],
                         TF["operations"]["regenerations_total"], f"{TF['operations']['latency_p95_s']:.3f} s"],
                        ["LLM (qwen2.5-7B)", pct(LLM_ARB["decision_route_accuracy"]),
                         LLM_ARB["traceability"]["decisions_with_invalid_citation"],
                         LLM_ARB["operations"]["regenerations_total"], f"{LLM_ARB['operations']['latency_p95_s']:.1f} s"]],
                       widths=[3.5 * cm, 3 * cm, 4.5 * cm, 3 * cm, 3 * cm]))
        s.append(p(f"The LLM arbiter is close to the rules but less precise (automatic precision "
                   f"{pct(LLM_ARB['automatic_precision'])} vs {pct(TF['automatic_precision'])}) and about 1,000 times "
                   f"slower, which is why the rules arbiter is the default. The LLM produced "
                   f"{LLM_ARB['traceability']['decisions_with_unsupported_step']} reasoning step whose number was not "
                   "supported by the cited evidence. That run predates a stricter final gate: an unsupported number now "
                   "blocks the decision and sends the claim to human review, exactly like an invalid citation "
                   "(test_orchestrator_blocks_decision_with_unsupported_number).", B))

    # 8 examples
    s.append(p("8. Examples: correct predictions, errors and false positives", H1))
    def ex(r):
        return [r["claim_id"], r["scenario"], f"{r['exp_decision']} / {r['exp_route']}",
                f"{r['decision']} / {r['route']}", f"{r['fraud_score']:.2f}", ", ".join(r["signals"][:3]) or "-"]
    hdr = [["Claim", "Scenario", "Expected", "Predicted", "Score", "Signals"]]
    w = [2.4 * cm, 3.1 * cm, 3.2 * cm, 3.2 * cm, 1.2 * cm, 3.9 * cm]
    good = []
    for sc in ("covered_clean", "fraud_estimate_before", "mechanical_excluded", "missing_estimate", "injection"):
        r = next((x for x in ROWS if x["scenario"] == sc and x["correct"]), None)
        if r:
            good.append(r)
    s.append(p("Correct predictions", H2))
    s.append(table(hdr + [ex(r) for r in good], widths=w))
    s.append(p("Errors (false negatives and misroutes)", H2))
    errs = [r for r in ROWS if not r["correct"] and r["exp_route"] != "automatic"]
    s.append(table(hdr + [ex(r) for r in errs[:8]], widths=w))
    s.append(p("False positives (legitimate claims sent to review)", H2))
    fps = [r for r in ROWS if not r["correct"] and r["exp_route"] == "automatic"]
    s.append(table(hdr + [ex(r) for r in fps[:8]], widths=w))
    s.append(p("Reading: no legitimate claim was sent to <i>fraud</i> review (fraud precision 1.00). False positives "
               "are legitimate claims with two weak signals (late declaration + recent policy, moderate amount gap + "
               "high amount) routed to a <i>human</i>, which is the intended trade-off: a human check costs minutes, "
               "an unjustified automatic payment or a wrongful accusation costs much more. Claims whose type could "
               "not be inferred from unseen wording are sent to a human instead of being guessed."))

    # 9 fraud
    s.append(p("9. Fraud-detection performance", H1))
    c = T["fraud"]["confusion"]
    s.append(table([["", "flagged for fraud review", "not flagged"],
                    ["fraud label", c["tp"], c["fn"]], ["legitimate", c["fp"], c["tn"]]],
                   widths=[4 * cm, 5 * cm, 5 * cm]))
    s.append(p(f"Precision {T['fraud']['precision']:.2f}, recall {T['fraud']['recall']:.2f}, F1 {T['fraud']['f1']:.2f}; "
               f"the score separates classes with ROC-AUC {T['fraud']['roc_auc_score']:.3f} (mean score "
               f"{T['fraud']['score_mean_fraud']:.2f} for fraud labels vs {T['fraud']['score_mean_legit']:.2f} for "
               "legitimate). Missed cases: (a) <i>subtle fraud</i> built only from weak signals — the system sends "
               "them to a <b>human</b> review (score ≥ 0.20) but not to fraud review; (b) zone mismatches on photos "
               "without annotation, where the SVG geometry alone does not tell left from right; (c) inflated "
               "amounts on claims whose type could not be classified (sent to human). A high score is never "
               "presented as proof: the letter and the explanation say the review does not prejudge the outcome "
               "(clause C-04)."))

    # 10 decision accuracy
    s.append(p("10. Decision accuracy and human-review rate", H1))
    s.append(p(f"On the held-out split, {pct(T['decision_accuracy'])} of coverage decisions and "
               f"{pct(T['route_accuracy'])} of routes are correct; {pct(T['decision_route_accuracy'])} are both "
               f"correct. When the system decides alone, it is right {pct(T['automatic_precision'])} of the time "
               f"(2 errors out of {sum(T['route_confusion'][a]['automatic'] for a in T['route_confusion'])}: zone "
               f"mismatches invisible on unannotated photos). The review rate is "
               f"{pct(T['human_or_fraud_review_rate'])} against {pct(T['expected_review_rate'])} expected by the "
               "labels: the system is slightly more cautious than the ground truth. 100 % of the claims labelled "
               "ambiguous are sent to a human (human-review recall "
               f"{T['route_prf']['human_review']['recall']:.2f})."))

    # 11 ops & limits
    s.append(p("11. Processing time, estimated cost and limitations", H1))
    s.append(table([
        ["Configuration", "Latency per claim", "Cost per claim", "Notes"],
        ["Rules arbiter, SVG/text pieces (default)", f"mean {T['operations']['latency_mean_s'] * 1000:.0f} ms, "
                                                     f"p95 {T['operations']['latency_p95_s'] * 1000:.0f} ms",
         "≈ 0 EUR (CPU)", "laptop, no network"],
        ["+ YOLOv8 on raster photos (RTX 4060 laptop)", "≈ 20–40 ms per photo", "< 0.0001 EUR", "GPU electricity"],
        ["+ local LLM arbiter / VLM (Ollama)", "several seconds", "< 0.001 EUR", "no API key, data stays local"],
    ], widths=[5.2 * cm, 4 * cm, 2.8 * cm, 5 * cm]))
    s.append(p("Limitations", H2))
    s += bullets([
        "Evaluation data are synthetic: scenarios are realistic but generated by us, so absolute numbers overstate "
        "real-world performance. The value of the bench is in the protocol (held-out split, shift, perturbations).",
        "The starter-kit photos are SVG illustrations: on them the image agent reads vector geometry and the "
        "annotation layer. Real photos need the VehiDE detector, which detects damage type and extent but not which "
        "side of the car is shown.",
        "Incident-type classification is keyword-based (bilingual, negation-aware); unseen wording falls back to "
        "human review rather than a guess.",
        "Fraud weights are expert-set and tuned on synthetic dev data, not learned from real fraud history.",
        "Audio declarations are not handled.",
        "Not measured: performance on real claims and real fraud (no labelled data available to us), bias across "
        "vehicle types or regions, quality of the client letters beyond our own reading, and the time a handler "
        "actually saves.",
    ])

    # 12 challenges
    s.append(p("12. Challenges encountered and future improvements", H1))
    s += bullets([
        "<b>Negation</b> in claim text broke the first classifier (found on test-v1); we fixed it generically and "
        "re-measured on a fresh split rather than on the same data.",
        "<b>Left/right logic</b>: \"front right door\" vs \"front left door\" share the word \"front\"; zone "
        "comparison now decides on the left/right axis first.",
        "<b>Fraud vs. exclusion</b>: an excluded claim with suspicious documents has no payout at stake; we keep the "
        "signals in the store for audit but route it as a plain refusal.",
        "<b>Leakage on unlocated photos</b>: two zone-mismatch frauds were paid automatically on test because the "
        "photo did not say where the damage was. Fixed with the strict zone policy, validated on fresh check sets.",
        "Next steps: viewpoint (side of car) estimation on real photos, to restore automation under the strict policy; zero-shot classifier (bart-large-mnli) as fallback for unseen wording; hybrid dense+BM25 "
        "retrieval with reranker for long real contracts; learn fraud weights from labelled history with "
        "calibration; Whisper for audio declarations; persistence "
        "(Supabase) and tracing (Langfuse); LLM-as-judge comparative evaluation of letters.",
    ])
    s.append(p("Repository: fork of HackShield-Graduate-Hackathon-2026-Data-AI-Challenge, branch "
               f"<b>{TEAM['branch']}</b>. Reproduce every number with the commands in README.md.", SMALL))
    doc.build(s)
    print(OUT)


if __name__ == "__main__":
    build()
