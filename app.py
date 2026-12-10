"""VeriClaim demo - team 42.   streamlit run app.py

Deux vues :
  - File de travail : tous les dossiers d'un jeu, tries par priorite (fraude, gestionnaire, automatique).
  - Dossier : verdict + verifications, puis onglets Decision, Pieces, Analyse, Preuves, Revue, Performance.
L'interface ne fait qu'afficher : toute la logique est dans le package vericlaim.
Choix d'ergonomie (sources dans docs/UI.md) : divulgation progressive de l'explication, onglets courts,
ce qui a ete verifie ET ce qui ne l'a pas ete, file triee comme dans les outils de gestion de sinistres.
"""
from __future__ import annotations

import base64
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from vericlaim import llm
from vericlaim.contract import ClauseIndex
from vericlaim.ingest import load_claims
from vericlaim.orchestrator import Options, run

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REVIEWS = RESULTS / "reviews.jsonl"
UPLOADS = RESULTS / "uploads"
POLICIES = ROOT / "data" / "synthetic-dataset" / "policies.json"

UPLOAD_SRC = "Nouveau dossier (déposer des fichiers)"
# label -> (claims file, results folder holding precomputed decisions for the work queue)
SOURCES = {
    "Cas jury (4 dossiers officiels)": (ROOT / "data" / "synthetic-dataset" / "claims.json", "jury"),
    "Dossier de démo (3 photos)": (ROOT / "data" / "sample-claim" / "claim.json", None),
    "Jeu de développement (120 dossiers)": (ROOT / "eval" / "data" / "dev" / "claims.json", "dev"),
    "Jeu de test (200 dossiers)": (ROOT / "eval" / "data" / "test" / "claims.json", "test"),
    "Jeu de test, vraies photos (200 dossiers)": (ROOT / "eval" / "data" / "test-photos" / "claims.json", "test-photos"),
}
QUEUE, CLAIM = "File de travail", "Dossier"

# ------------------------------------------------------------------ wording (French, plain language)
BLUE, GREY, ORANGE, GREEN, RED, INK = "#2F57D9", "#5A6478", "#C2621A", "#1E6B4F", "#B42318", "#3A4356"
ROUTE = {"automatic": ("Décision automatique", BLUE), "human_review": ("Revue gestionnaire", GREY),
         "fraud_review": ("Revue fraude", ORANGE)}
PRIORITY = {"fraud_review": 0, "human_review": 1, "automatic": 2}
OWNER = {"fraud_review": "Cellule fraude", "human_review": "Gestionnaire", "automatic": "Personne (automatique)"}
DECISION = {"covered": "Couvert", "not_covered": "Non couvert", "undetermined": "À déterminer"}
RISK = {"low": "faible", "medium": "moyen", "high": "élevé", "unknown": "non évalué"}
COVERAGE = {"collision_damage": "Collision", "theft": "Vol", "glass": "Bris de glace", "fire": "Incendie",
            "natural_disaster": "Catastrophe naturelle", "mechanical_breakdown": "Panne mécanique"}
INCIDENT = {"collision": "Collision", "theft": "Vol", "glass": "Bris de glace", "fire": "Incendie",
            "mechanical_breakdown": "Panne mécanique", "mechanical_failure": "Panne mécanique"}
SIGNAL = {
    "estimate_before_incident": "Devis daté d'avant le sinistre",
    "declared_before_incident": "Déclaration antérieure au sinistre",
    "amount_mismatch_major": "Montant déclaré très supérieur au devis",
    "amount_mismatch_minor": "Écart de montant avec le devis",
    "zone_mismatch_estimate_image": "Zone du devis différente de la photo",
    "zone_mismatch_description_image": "Zone décrite différente de la photo",
    "image_no_damage": "Aucune photo ne montre de dommage",
    "severity_mismatch": "Gravité décrite différente des photos",
    "type_mismatch": "Type de sinistre incohérent",
    "document_injection": "Instructions cachées dans un document",
    "late_declaration": "Déclaration tardive (plus de 30 jours)",
    "estimate_long_after_incident": "Devis établi longtemps après le sinistre",
    "policy_recent": "Police souscrite très récemment",
    "high_amount": "Montant élevé (plus de 8 000 €)",
}
STATE = {"invalid_input": "Entrée invalide", "low_quality": "Qualité insuffisante",
         "extraction_failed": "Extraction échouée", "citation_invalid": "Citation invalide",
         "needs_human_review": "Revue humaine requise"}
AGENT = {"form": "Formulaire", "policy": "Police", "document": "Devis (document)", "image": "Photos",
         "ingest": "Réception du dossier"}
STATUS = {"ok": "ok", "degraded": "dégradé", "failed": "échec", "skipped": "non lancé"}
CONSISTENCY = {"consistent": ("Cohérent", GREEN), "ambiguous": ("Ambigu", ORANGE),
               "inconsistent": ("Incohérent", RED)}
LEVEL = {"hard": "contradiction forte", "soft": "doute"}
DAMAGE = {"scratch": "rayure", "dent": "bosse", "tear": "déchirure", "puncture": "perforation",
          "broken_light": "feu cassé", "broken_glass": "vitre brisée", "missing_part": "pièce manquante"}
SEVERITY = {"none": "aucun", "minor": "léger", "moderate": "moyen", "severe": "important"}
SCENARIO = {
    "covered_clean": "Couvert, dossier propre", "covered_noisy": "Couvert, petits écarts",
    "fraud_amount_inflated": "Fraude : montant gonflé", "fraud_estimate_before": "Fraude : devis antidaté",
    "fraud_subtle": "Fraude subtile", "fraud_zone_mismatch": "Fraude : mauvaise zone",
    "injection": "Document piégé", "mechanical_excluded": "Panne mécanique (exclue)",
    "missing_estimate": "Devis manquant", "no_collision_coverage": "Garantie absente",
    "out_of_period": "Hors période", "photo_no_damage": "Photo sans dommage",
    "unreadable_document": "Document illisible",
}
EVAL_SETS = {"Test (200)": "test", "Test, vraies photos": "test-photos",
             "Test, sans règle de zone": "test-flag", "Test, arbitre LLM": "test-llm-arbiter",
             "Contrôle (nouveau tirage)": "check-zone-strict", "Développement": "dev", "Cas jury": "jury"}

# backend texts are written without accents (ASCII logs); restore them for display only
_ACCENTS = {
    "eligible": "éligible", "declare": "déclaré", "declaree": "déclarée", "declares": "déclarés",
    "declaration": "déclaration", "verifiable": "vérifiable", "verifiee": "vérifiée", "verifiees": "vérifiées",
    "verifie": "vérifié", "verifier": "vérifier", "decision": "décision", "Decision": "Décision",
    "anterieur": "antérieur", "anterieure": "antérieure", "reparation": "réparation", "inventee": "inventée",
    "materielles": "matérielles", "detectees": "détectées", "detecte": "détecté", "tiree": "tirée",
    "periode": "période", "validite": "validité", "ecart": "écart", "Ecart": "Écart", "eleve": "élevé",
    "Pieces": "Pièces", "piece": "pièce", "pieces": "pièces", "reglement": "règlement", "controle": "contrôle",
    "recommande": "recommandé", "recommandee": "recommandée", "mecanique": "mécanique", "Panne mecanique": "Panne mécanique",
    "portiere": "portière", "arriere": "arrière", "lateral": "latéral", "generee": "générée",
    "genere": "généré", "etre": "être", "validee": "validée", "valide": "validé", "prevue": "prévue",
    "s'eleve": "s'élève", "References": "Références", "Reference": "Référence", "references": "références",
    "Revue humaine": "Revue gestionnaire", "Transmis a": "Transmis à", "a la": "à la", "a votre": "à votre",
    "apres": "après", "Apres": "Après", "deja": "déjà", "assure": "assuré", "n'est du": "n'est dû", "inexploitables": "inexploitables",
    "qualite": "qualité", "illisible": "illisible", "non verifiee": "non vérifiée", "concordent": "concordent",
    "decrite": "décrite", "differente": "différente", "Gravite": "Gravité", "tres": "très", "superieur": "supérieur",
    "evalue": "évalué", "necessaire": "nécessaire", "interet": "intérêt", "precise": "précisé", "regles": "règles",
    "Regles": "Règles", "etape": "étape", "etapes": "étapes", "deduite": "déduite", "retenue": "retenue",
    "souscrite": "souscrite", "survenu": "survenu", "Montant eligible": "Montant éligible",
}
_ACC_RE = re.compile(r"(?<![\w'])(" + "|".join(sorted(map(re.escape, _ACCENTS), key=len, reverse=True)) + r")(?![\w])")


def fr(text: str | None) -> str:
    return _ACC_RE.sub(lambda m: _ACCENTS[m.group(1)], text or "")


st.set_page_config(page_title="VeriClaim - team 42", page_icon="🛡️", layout="wide")
st.markdown("""<style>
.vc-card{border-radius:12px;padding:18px 22px;margin:4px 0 10px 0;background:rgba(127,127,127,.08);
 border-left:8px solid var(--vc);}
.vc-card .t{font-size:1.5rem;font-weight:700;line-height:1.25;margin:0}
.vc-card .s{margin:.4rem 0 0 0;opacity:.92}
.vc-card ul.s{padding-left:1.1rem}
.vc-chips{margin-top:.55rem}
.vc-chip{display:inline-block;padding:3px 10px;border-radius:999px;margin:3px 6px 0 0;font-size:.82rem;
 font-weight:600;color:#fff}
.vc-check{display:inline-block;padding:2px 9px;border-radius:6px;margin:3px 6px 0 0;font-size:.8rem;
 border:1px solid var(--vc);color:var(--vc);font-weight:600}
.vc-kv{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;margin:.3rem 0 .8rem 0}
.vc-kv .k{opacity:.7}.vc-kv .v{font-weight:600}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
@st.cache_resource
def index() -> ClauseIndex:
    return ClauseIndex.from_markdown()


@st.cache_data(ttl=30, show_spinner=False)
def ollama_up() -> bool:
    return llm.available()


@st.cache_data
def claims_of(path: str):
    return {c.claim_id: c for c in load_claims(Path(path))}


def chip(text: str, color: str) -> str:
    return f"<span class='vc-chip' style='background:{color}'>{text}</span>"


def kv(rows: list[tuple[str, str]]) -> None:
    st.markdown("<div class='vc-kv'>" + "".join(f"<div class='k'>{k}</div><div class='v'>{v}</div>"
                                                for k, v in rows) + "</div>", unsafe_allow_html=True)


def eur(x) -> str:
    return "-" if x is None else f"{x:,.0f} €".replace(",", " ")


def safe_name(name: str) -> str:
    """Keep uploaded file names harmless: letters, digits, dot, dash, underscore."""
    stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in Path(name).name).strip("._")
    return stem[:80] or "fichier"


def headline(route: str, decision: str, amount) -> str:
    if route == "automatic" and decision == "covered":
        return f"Couvert : {eur(amount)} à verser"
    if route == "automatic" and decision == "not_covered":
        return "Non couvert : aucun montant dû"
    if route == "fraud_review":
        return "Transmis à la cellule fraude"
    return "Transmis à un gestionnaire"


def reasons(text: str) -> list[str]:
    """Backend explanation -> plain sentences: internal codes replaced by their wording."""
    for prefix in ("Transmis en revue fraude : ", "Revue humaine : "):  # route already shown by the card
        if text.startswith(prefix):
            text = text[len(prefix):]
    parts = [p for p in re.split(r"\s*;\s*|,\s+(?=[a-z_]+(?:,|\.|$))", text) if p.strip()]
    out = []
    for p in parts:
        p = re.sub(r"\.\.+", ".", p.strip()).rstrip(".").strip()
        p = re.sub(r"confiance faible (ev-[a-z0-9-]+)", r"preuve peu sûre (\1)", p)
        for code, lab in SIGNAL.items():
            p = re.sub(r"\b" + code + r"\b", lab.lower(), p)
        if p:
            p = fr(p)
            out.append(p[0].upper() + p[1:] + ".")
    return out


def confidence_words(c: float) -> str:
    return f"{'élevée' if c >= 0.85 else 'moyenne' if c >= 0.6 else 'faible'} ({c:.2f})"


def checks(dec, store, validation_errors) -> list[tuple[str, str]]:
    """What the system verified, and what it could not: (label, colour). Shown next to the verdict so the
    reader calibrates trust instead of taking the verdict at face value."""
    codes = {d["code"] for d in store.consistency.details} | {d.code for d in store.fraud.details}
    out = [("✓ Citations vérifiées", GREEN) if not validation_errors else ("✗ Citations invalides", RED)]
    if store.by_kind("estimate_amount"):
        out.append(("✗ Montant incohérent", RED) if codes & {"amount_mismatch_major"} else
                   ("⚠ Petit écart de montant", ORANGE) if "amount_mismatch_minor" in codes else
                   ("✓ Montant cohérent avec le devis", GREEN))
    else:
        out.append(("⚠ Pas de devis lisible", ORANGE))
    out.append(("✗ Dates incohérentes", RED) if codes & {"estimate_before_incident", "declared_before_incident"} else
               ("⚠ Délai inhabituel", ORANGE) if codes & {"late_declaration", "estimate_long_after_incident"} else
               ("✓ Dates cohérentes", GREEN))
    damaged = [e for e in store.by_kind("image_damage") if e.attributes.get("damaged")]
    if codes & {"zone_mismatch_estimate_image", "zone_mismatch_description_image"}:
        out.append(("✗ Zone de la photo différente", RED))
    elif damaged and any(e.attributes.get("sides") for e in damaged):
        out.append(("✓ Zone du dommage vérifiée sur photo", GREEN))
    elif damaged:
        out.append(("⚠ Zone du dommage non vérifiable sur photo", ORANGE))
    else:
        out.append(("⚠ Aucune photo de dommage exploitable", ORANGE))
    if "document_injection" in codes:
        out.append(("✗ Instructions cachées dans un document", RED))
    return out


def photo_with_boxes(path: Path, dets: list[dict]):
    """Draw the detector's damage boxes on the photo (display only)."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(img)
    w, h = img.size
    lw, fs = max(3, w // 250), max(14, w // 40)
    try:
        font = ImageFont.load_default(size=fs)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    shown = sorted((x for x in dets if x.get("conf", 0) >= 0.35), key=lambda x: -x["conf"])[:6]
    for det in shown:
        if not det.get("box"):
            continue
        x1, y1, x2, y2 = (det["box"][0] * w, det["box"][1] * h, det["box"][2] * w, det["box"][3] * h)
        d.rectangle([x1, y1, x2, y2], outline=(255, 140, 26), width=lw)
        label = f"{DAMAGE.get(det['type'], det['type'])} {det['conf']:.2f}"
        tx, ty = x1, max(0, y1 - fs - 6)
        bx = d.textbbox((tx + 4, ty + 2), label, font=font)
        d.rectangle([tx, ty, bx[2] + 4, bx[3] + 3], fill=(255, 140, 26))
        d.text((tx + 4, ty + 2), label, fill=(20, 20, 20), font=font)
    return img


@st.cache_data(show_spinner="Préparation de la file de travail...")
def queue_of(claims_path: str, results: str | None, stamp: float) -> pd.DataFrame:
    """One row per claim. Uses the decisions saved by the last evaluation run when they exist, otherwise
    runs the pipeline (small sets only)."""
    ids = list(claims_of(claims_path))
    saved = {}
    f = RESULTS / results / "decisions.jsonl" if results else None
    if f and f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)["decision"]
            saved[d["claim_id"]] = d
    rows = []
    for cid in ids:
        d = saved.get(cid)
        if d is None:
            d = run(claims_of(claims_path)[cid], index()).decision.model_dump(mode="json")
        why = reasons(d["explanation"])
        rows.append({"Dossier": cid, "File": OWNER[d["route"]],
                     "Décision": headline(d["route"], d["decision"], d["eligible_amount_eur"]),
                     "Risque de fraude": d["fraud_score"], "Motif principal": why[0] if why else "",
                     "_p": PRIORITY[d["route"]], "_amount": d["eligible_amount_eur"] or 0.0,
                     "_covered": d["route"] == "automatic" and d["decision"] == "covered"})
    df = pd.DataFrame(rows)
    return df.sort_values(["_p", "Risque de fraude"], ascending=[True, False]).reset_index(drop=True)


# ------------------------------------------------------------------ upload
def upload_form() -> Path | None:
    """Attachments first, then the declaration and the policy (pre-filled with a working example).
    Writes a claim.json in the starter-kit format to results/uploads/<id>/, so the uploaded claim goes
    through exactly the same loader and pipeline as the datasets."""
    st.markdown("## Nouveau dossier")
    st.caption("Déposez les photos et le devis, vérifiez la déclaration, puis lancez l'analyse. Le dossier passe "
               "par exactement le même pipeline que les jeux d'évaluation. Les fichiers restent sur cette machine.")
    pols = json.loads(POLICIES.read_text(encoding="utf-8")) if POLICIES.exists() else []
    today = datetime.now().date()
    with st.form("upload"):
        st.markdown("#### 1. Pièces jointes")
        u1, u2 = st.columns(2)
        photos = u1.file_uploader("Photos du dommage (JPG, PNG, WEBP, SVG)", type=["jpg", "jpeg", "png", "webp", "svg"],
                                  accept_multiple_files=True)
        docs = u2.file_uploader("Devis de réparation (PDF ou TXT)", type=["pdf", "txt"], accept_multiple_files=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 2. Déclaration")
            desc = st.text_area("Description du sinistre",
                                value="Éraflure sur l'aile avant gauche et la portière en sortant du parking.")
            d1, d2 = st.columns(2)
            inc_date = d1.date_input("Date du sinistre", value=today.replace(day=max(1, today.day - 1)),
                                     format="YYYY-MM-DD")
            decl_date = d2.date_input("Date de déclaration", value=today, format="YYYY-MM-DD")
            amount = st.number_input("Montant déclaré (€)", min_value=0.0, value=1850.0, step=50.0,
                                     help="0 = non renseigné")
            itype = st.selectbox("Type de sinistre", ["", "collision", "theft", "glass", "fire", "mechanical_breakdown"],
                                 format_func=lambda x: INCIDENT.get(x, "Déduire de la description"))
            location = st.text_input("Lieu (facultatif)")
        with c2:
            st.markdown("#### 3. Police d'assurance")
            pol_choice = st.selectbox("Police", ["Saisir une police"] + [
                f"{p['policy_id']} - {', '.join(COVERAGE.get(c, c) for c in p['coverage'])} - "
                f"franchise {p['deductible_eur']} €" for p in pols])
            st.caption("Champs utilisés seulement si vous saisissez une police :")
            cov = st.multiselect("Garanties", list(COVERAGE), default=["collision_damage"],
                                 format_func=lambda x: COVERAGE[x])
            deductible = st.number_input("Franchise (€)", min_value=0.0, value=300.0, step=50.0)
            p1, p2 = st.columns(2)
            eff_from = p1.date_input("Début de validité", value=today.replace(month=1, day=1), format="YYYY-MM-DD")
            eff_to = p2.date_input("Fin de validité", value=today.replace(month=12, day=31), format="YYYY-MM-DD")
        go = st.form_submit_button("Analyser le dossier", type="primary")
    if not go:
        return None
    claim_id = "CLM-UPLOAD-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = UPLOADS / claim_id
    folder.mkdir(parents=True, exist_ok=True)
    attachments, used = [], set()
    for f in list(photos or []) + list(docs or []):
        name = safe_name(f.name)
        while name in used:
            name = "1-" + name
        used.add(name)
        (folder / name).write_bytes(f.getvalue())
        attachments.append(name)
    raw = {"claim_id": claim_id, "declared_at": f"{decl_date}T12:00:00Z" if decl_date else None,
           "incident": {"date": str(inc_date) if inc_date else None, "description": desc.strip() or None,
                        "location": location.strip() or None},
           "estimated_amount_eur": amount or None, "attachments": attachments, "reported_by": "policyholder"}
    if itype:
        raw["incident"]["type"] = itype
    if pol_choice.startswith("Saisir"):
        raw["policy"] = {"policy_id": "POL-SAISIE", "coverage": cov, "deductible_eur": deductible,
                         "effective_from": str(eff_from), "effective_to": str(eff_to)}
    else:
        raw["policy_id"] = pol_choice.split(" - ")[0]
        (folder / "policies.json").write_text(json.dumps(pols, ensure_ascii=False), encoding="utf-8")
    (folder / "claim.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    return folder / "claim.json"


# ------------------------------------------------------------------ sidebar: navigation and global settings only
st.sidebar.title("🛡️ VeriClaim")
st.sidebar.caption("HackShield E2 · team 42 · prototype local, sans clé API")
avail_src = [k for k, (p, _) in SOURCES.items() if p.exists()]
src_name = st.sidebar.selectbox("Jeu de dossiers", [UPLOAD_SRC] + avail_src, index=1)
if st.session_state.get("src") != src_name:  # new source: start on its work queue
    st.session_state["src"] = src_name
    st.session_state["view"] = CLAIM if src_name == UPLOAD_SRC else QUEUE
    st.session_state.pop("cid", None)

if src_name == UPLOAD_SRC:
    if st.session_state.get("upload_path") and st.sidebar.button("Déposer un autre dossier"):
        st.session_state.pop("upload_path")
    if not st.session_state.get("upload_path"):
        new = upload_form()
        if new is None:
            st.stop()
        st.session_state["upload_path"] = str(new)
        st.rerun()  # redraw without the form
    claims_path, results_name = st.session_state["upload_path"], None
    claims = {c.claim_id: c for c in load_claims(Path(claims_path))}
else:
    claims_path, results_name = str(SOURCES[src_name][0]), SOURCES[src_name][1]
    claims = claims_of(claims_path)

goto = st.session_state.pop("_goto", None)  # a row clicked in the work queue (set before the widgets exist)
if goto in claims:
    st.session_state["cid"], st.session_state["view"] = goto, CLAIM
if st.session_state.get("cid") not in claims:
    st.session_state["cid"] = next(iter(claims))
view = st.sidebar.segmented_control("Vue", [QUEUE, CLAIM], key="view", required=True,
                                    help="File de travail : tous les dossiers, les plus urgents en haut. "
                                         "Dossier : le détail d'un dossier.")
cid = st.sidebar.selectbox("Dossier", list(claims), key="cid")

with st.sidebar.expander("Modèles IA locaux"):
    use_vlm = use_llm_x = False
    arb = "rules"
    if ollama_up():
        use_vlm = st.checkbox("Second avis sur les photos", help="Un modèle vision local (llama3.2-vision) donne en "
                              "plus la zone du dommage. S'il contredit le détecteur, la confiance baisse.")
        use_llm_x = st.checkbox("Lecture IA des devis difficiles", help="Si l'extraction par règles échoue, un LLM "
                                "local relit le devis. Sa réponse est validée par un schéma.")
        arb = st.radio("Décideur", ["rules", "llm"], horizontal=True,
                       format_func=lambda x: {"rules": "Règles", "llm": "LLM local"}[x],
                       help="Règles : rapide et déterministe (par défaut). LLM local : chaque citation est "
                            "vérifiée, et la réponse est régénérée si une citation est invalide.")
        st.caption("Avec un modèle IA, l'analyse prend de 10 à 60 secondes.")
    else:
        st.caption("Ollama n'est pas lancé : analyse 100 % déterministe (règles + détecteur photo). "
                   "Lancez `ollama serve` pour activer les options IA.")


# ------------------------------------------------------------------ view 1: work queue
if view == QUEUE:
    stamp = Path(claims_path).stat().st_mtime + (
        (RESULTS / results_name / "decisions.jsonl").stat().st_mtime
        if results_name and (RESULTS / results_name / "decisions.jsonl").exists() else 0)
    if not results_name and len(claims) > 30:
        st.info("Pas de décisions enregistrées pour ce jeu : lancez `python -m eval.run_eval`.")
        st.stop()
    q = queue_of(claims_path, results_name, stamp)
    st.markdown("### File de travail")
    st.caption(src_name)
    paid = q[q["_covered"]]
    with st.container(horizontal=True, wrap=True):  # wraps onto two lines on a narrow screen
        for lab, val, hlp in [
                ("Décidés seuls", f"{int((q['_p'] == 2).sum())} / {len(q)}",
                 "Couverts ou non couverts, sans intervention humaine."),
                ("Payé automatiquement", eur(paid["_amount"].sum()), None),
                ("Pour un gestionnaire", int((q["_p"] == 1).sum()), None),
                ("Pour la cellule fraude", int((q["_p"] == 0).sum()), None)]:
            st.metric(lab, val, help=hlp, border=True, width=185)
    st.caption("Les plus urgents en haut : cellule fraude, puis gestionnaire, puis décisions automatiques. "
               "Cliquez sur une ligne pour ouvrir le dossier.")
    sel = st.dataframe(
        q[["Dossier", "File", "Décision", "Risque de fraude", "Motif principal"]].rename(columns={"File": "À traiter par"}),
        width="stretch", hide_index=True, on_select="rerun", selection_mode="single-row", key="queue_table",
        column_config={"Dossier": st.column_config.TextColumn(width="medium"),
                       "Risque de fraude": st.column_config.ProgressColumn(
            "Risque de fraude", min_value=0.0, max_value=1.0, format="%.2f",
            help="Signal, pas une preuve. À partir de 0,50 : cellule fraude.")})
    rows = sel.selection.rows if sel and sel.selection else []
    if rows:
        st.session_state["_goto"] = q.iloc[rows[0]]["Dossier"]
        st.session_state.pop("queue_table", None)
        st.rerun()
    st.stop()


# ------------------------------------------------------------------ view 2: one claim
claim = claims[cid]
key = (src_name, st.session_state.get("upload_path"), cid, arb, use_vlm, use_llm_x)
if st.session_state.get("run_key") != key:
    with st.spinner("Analyse du dossier : agents, auditeur, score de fraude, décision, vérification des citations..."):
        st.session_state["run"] = run(claim, index(), Options(arbiter=arb, use_vlm=use_vlm,
                                                              use_llm_extraction=use_llm_x))
    st.session_state["run_key"] = key
res = st.session_state["run"]
dec, store = res.decision, res.store

# level 1 of the explanation: the verdict, the main reasons, and what was checked
label, color = ROUTE[dec.route]
why = reasons(dec.explanation)
if dec.route == "fraud_review" and store.fraud.details:
    why = [SIGNAL.get(d.code, d.code) + "." for d in store.fraud.details][:4]
st.markdown(f"#### {dec.claim_id}")
st.markdown(
    f"<div class='vc-card' style='--vc:{color}'><p class='t'>{headline(dec.route, dec.decision, dec.eligible_amount_eur)}</p>"
    + ("<ul class='s'>" + "".join(f"<li>{w}</li>" for w in why[:4]) + "</ul>" if len(why) > 1
       else f"<p class='s'>{why[0] if why else fr(dec.explanation)}</p>")
    + f"<div class='vc-chips'>{chip(label, color)}"
    f"{chip('Risque de fraude ' + RISK.get(dec.fraud_risk, dec.fraud_risk) + f' ({dec.fraud_score:.2f})', INK)}"
    f"{chip('Confiance ' + confidence_words(dec.confidence), INK)}</div>"
    f"<div class='vc-chips'>" + "".join(f"<span class='vc-check' style='--vc:{c}'>{t}</span>"
                                       for t, c in checks(dec, store, res.validation_errors))
    + "</div></div>", unsafe_allow_html=True)
st.caption(f"Analysé en {res.latency_s * 1000:.0f} ms · {len(store.evidences)} preuves · "
           f"{res.model_calls} appel(s) à un modèle IA · coût estimé {res.est_cost_eur:.4f} €")


@st.fragment
def lie_test(dec, store, retrieval) -> None:
    """Falsify the decision like a hallucinating model would, then run it through the final gate.
    A fragment: clicking reruns only this block, so the page stays on the Decision tab."""
    with st.expander("Test anti-hallucination : et si le décideur mentait ?"):
        st.caption("On modifie volontairement la décision, comme le ferait un modèle d'IA qui hallucine, "
                   "puis on la passe par le même contrôle final que toutes les décisions (règles ou LLM).")
        lie = st.radio("Mensonge à injecter", ["invent", "amount"], horizontal=True,
                       format_func={"invent": "Citer une preuve qui n'existe pas",
                                    "amount": "Annoncer un montant que rien ne justifie"}.get)
        if not st.button("Lancer le test", type="primary"):
            return
        from vericlaim.orchestrator import guard
        bad = dec.model_copy(deep=True)
        if lie == "invent":
            bad.reasoning[0].citations.append("ev-photo-inventee-damage")
            bad.citations.append("ev-photo-inventee-damage")
            what = "l'étape 1 cite aussi une photo `ev-photo-inventee-damage` qui n'existe pas"
        else:
            bad.reasoning[-1].statement += " Montant eligible : 12 345 EUR."
            bad.eligible_amount_eur = 12345.0
            what = "la décision annonce **12 345 € à verser**, un montant qu'aucune preuve ne contient"
        checked, errs = guard(bad, store, index(), retrieval)
        blocking = [e for e in errs if e.startswith(("citation_invalid", "unsupported"))]
        l, r = st.columns(2)
        with l:
            st.markdown(f"**1. Décision falsifiée :** {what}.")
        with r:
            plain = []
            for e in blocking:
                m = re.search(r"evidence '([^']+)' not in EvidenceStore", e)
                if m:
                    plain.append(f"la preuve `{m.group(1)}` n'existe pas dans le dossier")
                elif "eligible amount" in e:
                    plain.append("le montant à verser ne découle d'aucune étape du raisonnement")
                elif e.startswith("unsupported") and " states " in e:
                    nums = re.findall(r"\d+(?:\.\d+)?", e.split(" states ", 1)[1].split("not found")[0])
                    plain.append(", ".join(eur(float(n)) for n in nums) + " : aucune preuve citée ne contient ce chiffre")
                elif not e.startswith("citation_invalid: decision citations differ"):
                    plain.append(e.split(":", 1)[-1].strip())
            st.markdown("**2. Contrôle final :**\n" + "\n".join(f"- {x}" for x in dict.fromkeys(plain)))
            st.caption("Codes : " + ", ".join(sorted({e.split(":")[0] for e in blocking})))
        if blocking:
            st.success(f"**Bloqué.** Avant : {ROUTE[dec.route][0]}"
                       + (f", {eur(dec.eligible_amount_eur)}" if dec.eligible_amount_eur else "")
                       + f". Après : {ROUTE[checked.route][0]}, sans montant. "
                       "Une décision qui n'est pas vérifiable n'est jamais appliquée.")
        else:
            st.error("Non bloqué.")


@st.fragment
def review_panel(dec) -> None:
    """A fragment, so saving a review does not send the page back to the first tab."""
    st.subheader("Revue par un gestionnaire")
    if dec.route == "automatic":
        st.info("Ce dossier a été décidé automatiquement. Un gestionnaire peut quand même le contre-vérifier.")
    else:
        st.warning(f"Dossier en file « {ROUTE[dec.route][0]} ». Motifs : " + " ".join(reasons(dec.explanation)))
    finals = {"covered": "Couvert", "not_covered": "Non couvert", "request_documents": "Demander des pièces",
              "escalate_fraud_unit": "Transmettre à la cellule fraude"}
    with st.form("review"):
        reviewer = st.text_input("Gestionnaire", value="gestionnaire-1")
        final = st.selectbox("Décision finale", list(finals), format_func=finals.get)
        amount = st.number_input("Montant accordé (€)", value=float(dec.eligible_amount_eur or 0.0), step=10.0)
        comment = st.text_area("Justification (obligatoire)")
        if st.form_submit_button("Enregistrer la revue"):
            if not comment.strip():
                st.error("La justification est obligatoire.")
            else:
                RESULTS.mkdir(exist_ok=True)
                with open(REVIEWS, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"claim_id": dec.claim_id, "at": datetime.now().isoformat(timespec="seconds"),
                                         "reviewer": reviewer, "system_route": dec.route,
                                         "system_decision": dec.decision, "final_decision": final,
                                         "amount_eur": amount, "comment": comment}, ensure_ascii=False) + "\n")
                st.success("Revue enregistrée (results/reviews.jsonl) : la piste d'audit garde la décision du "
                           "système et celle du gestionnaire.")
    if REVIEWS.exists():
        st.markdown("**Revues enregistrées**")
        st.dataframe(pd.read_json(REVIEWS, lines=True), width="stretch", hide_index=True)


@st.fragment
def performance_panel() -> None:
    """A fragment, so switching the evaluated set does not send the page back to the first tab."""
    avail = {k: v for k, v in EVAL_SETS.items() if (RESULTS / v / "metrics.json").exists()}
    if not avail:
        st.info("Lancer : python -m eval.run_eval --split test --perturb")
        return
    choice = st.segmented_control("Jeu évalué", list(avail), default=next(iter(avail)), required=True,
                                  help="Test : 200 dossiers jamais utilisés pour régler le système. "
                                       "« Sans règle de zone » : même test, sans l'exigence de zone vérifiée.")
    m = json.loads((RESULTS / avail[choice] / "metrics.json").read_text(encoding="utf-8"))
    rows = json.loads((RESULTS / avail[choice] / "rows.json").read_text(encoding="utf-8")) \
        if (RESULTS / avail[choice] / "rows.json").exists() else []
    wrong_paid = sum(1 for r in rows if r.get("route") == "automatic" and r.get("exp_route") != "automatic")
    k = st.columns(4) + st.columns(4)
    k[0].metric("Payés à tort automatiquement", wrong_paid if rows else "-",
                help="Dossiers décidés automatiquement alors qu'ils devaient aller en revue.")
    k[1].metric("Précision des décisions auto", f"{m['automatic_precision']:.1%}")
    k[2].metric("Réglés sans gestionnaire", f"{1 - m['human_or_fraud_review_rate']:.1%}")
    k[3].metric("Décision et file exactes", f"{m['decision_route_accuracy']:.1%}")
    k[4].metric("Fraude : précision / rappel", f"{m['fraud']['precision']:.2f} / {m['fraud']['recall']:.2f}")
    k[5].metric("Citations invalides", m["traceability"]["decisions_with_invalid_citation"])
    k[6].metric("Temps par dossier (p95)", f"{m['operations']['latency_p95_s'] * 1000:.0f} ms")
    k[7].metric("Coût par dossier", f"{m['operations']['cost_per_claim_eur']:.4f} €")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Exactitude par type de dossier**")
        st.bar_chart(pd.Series({SCENARIO.get(kk, kk): v["accuracy"] for kk, v in m["per_scenario"].items()}),
                     horizontal=True)
        st.markdown("**File** (lignes : attendue, colonnes : obtenue)")
        st.dataframe(pd.DataFrame(m["route_confusion"]).T.rename(index=lambda r: ROUTE[r][0],
                                                                 columns=lambda r: ROUTE[r][0]), width="stretch")
    with c2:
        st.markdown("**Scores de fraude** : dossiers frauduleux vs légitimes")
        h = m["fraud"]["score_histogram"]
        bins = sorted({float(x) for x in list(h["fraud"]) + list(h["legit"])})
        st.bar_chart(pd.DataFrame({"fraude": [h["fraud"].get(str(b), 0) for b in bins],
                                   "légitime": [h["legit"].get(str(b), 0) for b in bins]},
                                  index=[f"{b:.1f}" for b in bins]))
        if "perturbations" in m:
            st.markdown("**Dossiers abîmés** (photo floue, devis illisible...) : sortie expliquée, jamais un crash")
            st.dataframe(pd.DataFrame({kk: {"traités": f"{v['handled_rate']:.0%}", "crashs": v["crashes"]}
                                       for kk, v in m["perturbations"].items()}).T, width="stretch")
    with st.expander(f"Erreurs ({len(m['errors'])})"):
        st.dataframe(pd.DataFrame(m["errors"]), width="stretch", hide_index=True)


tabs = st.tabs(["Décision", "Pièces", "Analyse", "Preuves", "Revue", "Performance"])

# ------------------------------------------------------------------ decision (levels 2 to 4 of the explanation)
with tabs[0]:
    c1, c2 = st.columns([3, 2])
    with c1:
        if res.validation_errors:
            st.error("Vérification des citations : " + " ; ".join(res.validation_errors))
        else:
            st.success(f"Les {len(dec.citations)} citations ont été vérifiées : elles existent, sont bien formées, "
                       "et chaque chiffre correspond à la preuve citée.")
        st.subheader(f"Raisonnement pas à pas ({'règles' if dec.arbiter == 'rules' else 'LLM local'})")
        for n, s in enumerate(dec.reasoning, 1):
            st.markdown(f"**{n}.** {fr(s.statement)}")
            with st.expander(f"Sources de l'étape {n} ({len(s.citations)})"):
                for c in s.citations:
                    if c.startswith("ev-"):
                        e = store.get(c)
                        st.markdown(f"- `{c}` : {fr(e.claim) if e else 'INTROUVABLE'}")
                    else:
                        cl = index().get(c)
                        st.markdown(f"- clause `{c}` *{cl.title if cl else 'INTROUVABLE'}* : {cl.text if cl else ''}")
    with c2:
        st.subheader("Chiffres")
        kv([("Montant éligible", eur(dec.eligible_amount_eur)), ("Confiance", confidence_words(dec.confidence)),
            ("Risque de fraude", f"{dec.fraud_score:.2f} ({RISK.get(dec.fraud_risk, dec.fraud_risk)})")])
        st.caption("Le score de fraude est un signal, pas une preuve (clause C-04). "
                   "À partir de 0,50 : cellule fraude ; de 0,20 à 0,50 : gestionnaire.")
        if store.fraud.details:
            st.markdown("**Signaux de fraude**")
            for d in store.fraud.details:
                st.markdown(f"- **{SIGNAL.get(d.code, d.code)}** (poids {d.weight:.2f})  \n  {fr(d.description)}")
        if dec.error_states:
            st.warning("États : " + ", ".join(STATE.get(e.value, e.value) for e in dec.error_states))
        with st.expander("Projet de lettre au client"):
            st.text(fr(res.letter))
        st.download_button("Décision complète (JSON)", json.dumps(res.to_dict(), indent=1, ensure_ascii=False),
                           file_name=f"{dec.claim_id}-decision.json")
    lie_test(dec, store, res.retrieval)

# ------------------------------------------------------------------ attachments
with tabs[1]:
    c1, c2 = st.columns([1, 1])
    with c1:
        f = claim.form
        st.subheader("Déclaration")
        st.markdown(f"> {f.get('description') or '*(pas de description)*'}")
        kv([("Date du sinistre", f.get("incident_date") or "manquante"),
            ("Déclaré le", (f.get("declared_at") or "-")[:10]),
            ("Montant déclaré", eur(f.get("estimated_amount_eur"))),
            ("Type déclaré", INCIDENT.get(f.get("incident_type"), f.get("incident_type") or "non précisé")),
            *([("Lieu", f["location"])] if f.get("location") else [])])
        st.subheader("Police d'assurance")
        pol = claim.policy
        if not pol:
            st.error("Police introuvable")
        else:
            kv([("Police", pol.get("policy_id") or "-"),
                ("Garanties", ", ".join(COVERAGE.get(c, c) for c in pol.get("coverage") or []) or "aucune"),
                ("Franchise", eur(pol.get("deductible_eur"))),
                ("Validité", f"du {pol.get('effective_from') or '?'} au {pol.get('effective_to') or '?'}")])
        for i in claim.issues:
            st.error(f"{STATE.get(i.state.value, i.state.value)} : {fr(i.message)} {('(' + i.source_ref + ')') if i.source_ref else ''}")
        with st.expander("Données brutes (JSON)"):
            st.json({"form": f, "policy": pol})
    with c2:
        st.subheader("Pièces jointes")
        if not claim.attachments:
            st.info("Aucune pièce jointe.")
        for a in claim.attachments:
            ev = next((e for e in store.by_kind("image_damage") if e.source_ref == a.ref), None)
            st.markdown(f"**{a.ref}**")
            if a.path.suffix.lower() == ".svg":
                b64 = base64.b64encode(a.path.read_bytes()).decode()
                st.markdown(f"<img src='data:image/svg+xml;base64,{b64}' width='100%'/>", unsafe_allow_html=True)
            elif a.kind == "image":
                dets = (ev.attributes.get("detections") if ev else None) or []
                try:
                    st.image(photo_with_boxes(a.path, dets) if dets else str(a.path), width="stretch",
                             caption="Cadres orange : dommages trouvés par le détecteur (score ≥ 0,35)" if dets else None)
                except Exception:
                    st.warning("Image illisible.")
            elif a.path.suffix.lower() == ".txt":
                st.code(a.path.read_text(encoding="utf-8", errors="replace")[:1500], language=None)
            else:
                st.caption("PDF : le texte est extrait par l'agent document (onglet Analyse).")
            if ev:
                at = ev.attributes
                kinds = ", ".join(DAMAGE.get(t, t) for t in at.get("damage_types") or [])
                seen = f"dommage {SEVERITY.get(at.get('severity'), '')}" if at.get("damaged") else "pas de dommage visible"
                where = f" · zone : {fr(at.get('zone'))}" if at.get("sides") else " · zone non identifiable sur la photo"
                st.caption(f"Analyse : {seen}{' (' + kinds + ')' if kinds else ''}{where if at.get('damaged') else ''}"
                           f" · confiance {ev.confidence:.2f}")

# ------------------------------------------------------------------ specialists + auditor
with tabs[2]:
    st.subheader("Étapes du traitement")
    st.caption("L'orchestrateur est du code déterministe : il lance les agents en parallèle, les relance en cas "
               "d'échec et note le statut de chaque étape.")
    st.dataframe(pd.DataFrame([{"Étape": AGENT.get(s["stage"], s["stage"]), "Statut": STATUS.get(s["status"], s["status"]),
                                "Tentatives": s.get("attempts"), "Durée (ms)": round(s.get("latency_s", 0) * 1000, 1),
                                "Preuves": s.get("evidences"), "Incidents": len(s.get("issues") or [])}
                               for s in res.stages]), width="stretch", hide_index=True)
    for agent in ("form", "policy", "document", "image"):
        evs = [e for e in store.evidences if e.produced_by == agent]
        iss = [i for i in store.issues if i.agent == agent]
        with st.expander(f"{AGENT[agent]} : {len(evs)} preuve(s), {len(iss)} incident(s)", expanded=agent == "image"):
            for e in evs:
                st.markdown(f"- {fr(e.claim)}  \n  `{e.evidence_id}` · confiance {e.confidence:.2f}")
            for i in iss:
                st.warning(f"{STATE.get(i.state.value, i.state.value)} : {fr(i.message)} {('(' + i.source_ref + ')') if i.source_ref else ''}")
    st.subheader("Auditeur de cohérence")
    clabel, ccolor = CONSISTENCY[store.consistency.status]
    st.markdown(chip(clabel, ccolor), unsafe_allow_html=True)
    if not store.consistency.details:
        st.caption("Aucune contradiction entre la déclaration, le devis et les photos.")
    for fd in store.consistency.details:
        st.markdown(f"- **{SIGNAL.get(fd['code'], fd['code'])}** ({LEVEL.get(fd['level'], fd['level'])}) : "
                    f"{fr(fd['message'])}  \n  preuves : `{', '.join(fd['evidence_ids'])}`")

# ------------------------------------------------------------------ evidence store
with tabs[3]:
    st.subheader("Toutes les preuves du dossier")
    st.caption("C'est tout ce que voit le décideur : il n'a jamais accès aux fichiers bruts. "
               "Chaque preuve a un identifiant, une source et une confiance (schéma contracts/evidence-store.schema.json).")
    st.dataframe(pd.DataFrame([{"Identifiant": e.evidence_id, "Source": e.source_type, "Fichier / champ": e.source_ref,
                                "Ce que dit la preuve": fr(e.claim), "Confiance": e.confidence,
                                "Agent": AGENT.get(e.produced_by, e.produced_by)}
                               for e in store.evidences]), width="stretch", hide_index=True)
    st.download_button("Télécharger les preuves (JSON)", store.model_dump_json(indent=1),
                       file_name=f"{dec.claim_id}-evidence-store.json")
    with st.expander("JSON complet"):
        st.json(json.loads(store.model_dump_json()))

with tabs[4]:
    review_panel(dec)

with tabs[5]:
    performance_panel()
