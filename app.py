"""VeriClaim demo - team 42.   streamlit run app.py

Onglets : Dossier -> Specialistes -> Preuves -> Decision -> Revue humaine -> Evaluation
L'interface ne fait qu'afficher : toute la logique est dans le package vericlaim.
"""
from __future__ import annotations

import base64
import io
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

UPLOAD_SRC = "Nouveau dossier (deposer des fichiers)"
SOURCES = {
    "Cas jury (4 dossiers officiels)": ROOT / "data" / "synthetic-dataset" / "claims.json",
    "Dossier de demo (3 photos)": ROOT / "data" / "sample-claim" / "claim.json",
    "Jeu de developpement (120 dossiers)": ROOT / "eval" / "data" / "dev" / "claims.json",
    "Jeu de test (200 dossiers)": ROOT / "eval" / "data" / "test" / "claims.json",
    "Jeu de test, vraies photos (200 dossiers)": ROOT / "eval" / "data" / "test-photos" / "claims.json",
}

# ------------------------------------------------------------------ wording (French, plain language)
BLUE, GREY, ORANGE, GREEN, RED = "#2F57D9", "#5A6478", "#C2621A", "#1E6B4F", "#B42318"
ROUTE = {"automatic": ("Decision automatique", BLUE), "human_review": ("Revue humaine", GREY),
         "fraud_review": ("Revue fraude", ORANGE)}
DECISION = {"covered": "Couvert", "not_covered": "Non couvert", "undetermined": "A determiner"}
RISK = {"low": "faible", "medium": "moyen", "high": "eleve", "unknown": "non evalue"}
COVERAGE = {"collision_damage": "Collision", "theft": "Vol", "glass": "Bris de glace", "fire": "Incendie",
            "natural_disaster": "Catastrophe naturelle", "mechanical_breakdown": "Panne mecanique"}
INCIDENT = {"collision": "Collision", "theft": "Vol", "glass": "Bris de glace", "fire": "Incendie",
            "mechanical_breakdown": "Panne mecanique", "mechanical_failure": "Panne mecanique"}
SIGNAL = {
    "estimate_before_incident": "Devis date d'avant le sinistre",
    "declared_before_incident": "Declaration anterieure au sinistre",
    "amount_mismatch_major": "Montant declare tres superieur au devis",
    "amount_mismatch_minor": "Ecart de montant avec le devis",
    "zone_mismatch_estimate_image": "Zone du devis differente de la photo",
    "zone_mismatch_description_image": "Zone decrite differente de la photo",
    "image_no_damage": "Aucune photo ne montre de dommage",
    "severity_mismatch": "Gravite decrite differente des photos",
    "type_mismatch": "Type de sinistre incoherent",
    "document_injection": "Instructions cachees dans un document",
    "late_declaration": "Declaration tardive (plus de 30 jours)",
    "estimate_long_after_incident": "Devis etabli longtemps apres le sinistre",
    "policy_recent": "Police souscrite tres recemment",
    "high_amount": "Montant eleve (plus de 8 000 EUR)",
}
STATE = {"invalid_input": "Entree invalide", "low_quality": "Qualite insuffisante",
         "extraction_failed": "Extraction echouee", "citation_invalid": "Citation invalide",
         "needs_human_review": "Revue humaine requise"}
AGENT = {"form": "Formulaire", "policy": "Police", "document": "Devis (document)", "image": "Photos",
         "ingest": "Reception du dossier"}
STATUS = {"ok": "ok", "degraded": "degrade", "failed": "echec", "skipped": "non lance"}
CONSISTENCY = {"consistent": ("Coherent", GREEN), "ambiguous": ("Ambigu", ORANGE),
               "inconsistent": ("Incoherent", RED)}
LEVEL = {"hard": "contradiction forte", "soft": "doute"}
DAMAGE = {"scratch": "rayure", "dent": "bosse", "tear": "dechirure", "puncture": "perforation",
          "broken_light": "feu casse", "broken_glass": "vitre brisee", "missing_part": "piece manquante"}
SEVERITY = {"none": "aucun", "minor": "leger", "moderate": "moyen", "severe": "important"}
SCENARIO = {
    "covered_clean": "Couvert, dossier propre", "covered_noisy": "Couvert, petits ecarts",
    "fraud_amount_inflated": "Fraude : montant gonfle", "fraud_estimate_before": "Fraude : devis antidate",
    "fraud_subtle": "Fraude subtile", "fraud_zone_mismatch": "Fraude : mauvaise zone",
    "injection": "Document piege", "mechanical_excluded": "Panne mecanique (exclue)",
    "missing_estimate": "Devis manquant", "no_collision_coverage": "Garantie absente",
    "out_of_period": "Hors periode", "photo_no_damage": "Photo sans dommage",
    "unreadable_document": "Document illisible",
}
EVAL_SETS = {"Test (200 dossiers)": "test", "Test, vraies photos": "test-photos",
             "Test, arbitre LLM": "test-llm-arbiter", "Developpement": "dev", "Cas jury": "jury"}

st.set_page_config(page_title="VeriClaim - team 42", layout="wide")
st.markdown("""<style>
.vc-card{border-radius:12px;padding:18px 22px;margin:6px 0 14px 0;background:rgba(127,127,127,.08);
 border-left:8px solid var(--vc);}
.vc-card .t{font-size:1.45rem;font-weight:700;line-height:1.25;margin:0}
.vc-card .s{margin:.35rem 0 0 0;opacity:.9}
.vc-chips{margin-top:.6rem}
.vc-chip{display:inline-block;padding:3px 10px;border-radius:999px;margin:3px 6px 0 0;font-size:.82rem;
 font-weight:600;color:#fff}
.vc-kv{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;margin:.3rem 0 .8rem 0}
.vc-kv .k{opacity:.7}.vc-kv .v{font-weight:600}
</style>""", unsafe_allow_html=True)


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
    return "-" if x is None else f"{x:,.0f} EUR".replace(",", " ")


def safe_name(name: str) -> str:
    """Keep uploaded file names harmless: letters, digits, dot, dash, underscore."""
    stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in Path(name).name).strip("._")
    return stem[:80] or "fichier"


def headline(dec) -> str:
    if dec.route == "automatic" and dec.decision == "covered":
        return f"Couvert : {eur(dec.eligible_amount_eur)} a verser"
    if dec.route == "automatic" and dec.decision == "not_covered":
        return "Non couvert : aucun montant du"
    if dec.route == "fraud_review":
        return "Transmis a la cellule fraude"
    return "Transmis a un gestionnaire"


def reasons(text: str) -> list[str]:
    """Backend explanation -> plain sentences: internal codes replaced by their wording."""
    import re
    for prefix in ("Transmis en revue fraude : ", "Revue humaine : "):  # route already shown by the card
        if text.startswith(prefix):
            text = text[len(prefix):]
    parts = [p for p in re.split(r"\s*;\s*|,\s+(?=[a-z_]+(?:,|\.|$))", text) if p.strip()]
    out = []
    for p in parts:
        p = re.sub(r"\.\.+", ".", p.strip()).rstrip(".").strip()
        p = re.sub(r"confiance faible (ev-[a-z0-9-]+)", r"preuve peu sure (\1)", p)
        for code, lab in SIGNAL.items():
            p = re.sub(r"\b" + code + r"\b", lab.lower(), p)
        if p:
            out.append(p[0].upper() + p[1:] + ".")
    return out


def subtitle(dec, store) -> str:
    if dec.route == "fraud_review" and store.fraud.details:
        return "Signaux : " + " ; ".join(SIGNAL.get(d.code, d.code).lower() for d in store.fraud.details) + "."
    r = reasons(dec.explanation)
    return " ".join(r) if dec.route == "automatic" else " ".join(r[:3])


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


# ------------------------------------------------------------------ upload
def upload_form() -> Path | None:
    """Claim form + attachments. Writes a claim.json in the starter-kit format to results/uploads/<id>/
    so the uploaded claim goes through exactly the same loader and pipeline as the datasets."""
    st.markdown("## Nouveau dossier")
    st.caption("Remplissez la declaration et deposez les photos et le devis. Le dossier passe par exactement "
               "le meme pipeline que les jeux d'evaluation. Les fichiers restent sur cette machine.")
    pols = json.loads(POLICIES.read_text(encoding="utf-8")) if POLICIES.exists() else []
    with st.form("upload"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Declaration")
            desc = st.text_area("Description du sinistre", placeholder="Ex. : choc a l'arriere en sortant d'un parking.")
            inc_date = st.date_input("Date du sinistre", value=None, format="YYYY-MM-DD")
            decl_date = st.date_input("Date de declaration", value=datetime.now().date(), format="YYYY-MM-DD")
            amount = st.number_input("Montant declare (EUR)", min_value=0.0, value=0.0, step=50.0,
                                     help="0 = non renseigne")
            itype = st.selectbox("Type de sinistre", ["", "collision", "theft", "glass", "fire", "mechanical_breakdown"],
                                 format_func=lambda x: INCIDENT.get(x, "Deduire de la description"))
            location = st.text_input("Lieu (facultatif)")
        with c2:
            st.markdown("#### Police d'assurance")
            pol_choice = st.selectbox("Police", ["Saisir une police"] + [
                f"{p['policy_id']} - {', '.join(COVERAGE.get(c, c) for c in p['coverage'])} - "
                f"franchise {p['deductible_eur']} EUR" for p in pols])
            st.caption("Champs utilises seulement si vous saisissez une police :")
            cov = st.multiselect("Garanties", list(COVERAGE), default=["collision_damage"],
                                 format_func=lambda x: COVERAGE[x])
            deductible = st.number_input("Franchise (EUR)", min_value=0.0, value=300.0, step=50.0)
            p1, p2 = st.columns(2)
            eff_from = p1.date_input("Debut de validite", value=datetime(datetime.now().year, 1, 1).date(),
                                     format="YYYY-MM-DD")
            eff_to = p2.date_input("Fin de validite", value=datetime(datetime.now().year, 12, 31).date(),
                                   format="YYYY-MM-DD")
        st.markdown("#### Pieces jointes")
        u1, u2 = st.columns(2)
        photos = u1.file_uploader("Photos du dommage (JPG, PNG, WEBP, SVG)", type=["jpg", "jpeg", "png", "webp", "svg"],
                                  accept_multiple_files=True)
        docs = u2.file_uploader("Devis de reparation (PDF ou TXT)", type=["pdf", "txt"], accept_multiple_files=True)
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


# ------------------------------------------------------------------ sidebar
st.sidebar.title("VeriClaim")
st.sidebar.caption("HackShield E2 - team 42 - prototype local, sans cle API")
src_name = st.sidebar.selectbox("Source", [UPLOAD_SRC] + [k for k, v in SOURCES.items() if v.exists()], index=1)
if src_name == UPLOAD_SRC:
    if st.session_state.get("upload_path") and st.sidebar.button("Deposer un autre dossier"):
        st.session_state.pop("upload_path")
    if not st.session_state.get("upload_path"):
        new = upload_form()
        if new is None:
            st.stop()
        st.session_state["upload_path"] = str(new)
        st.rerun()  # redraw without the form
    claims = {c.claim_id: c for c in load_claims(Path(st.session_state["upload_path"]))}
else:
    claims = claims_of(str(SOURCES[src_name]))
cid = st.sidebar.selectbox("Dossier", list(claims))

st.sidebar.markdown("**Modeles IA locaux**")
use_vlm = use_llm_x = False
arb = "rules"
if ollama_up():
    use_vlm = st.sidebar.checkbox("Second avis sur les photos", help="Un modele vision local (llama3.2-vision) "
                                  "donne en plus la zone du dommage. S'il contredit le detecteur, la confiance baisse.")
    use_llm_x = st.sidebar.checkbox("Lecture IA des devis difficiles", help="Si l'extraction par regles echoue, "
                                    "un LLM local relit le devis. Sa reponse est validee par un schema.")
    arb = st.sidebar.radio("Decideur", ["rules", "llm"], horizontal=True,
                           format_func=lambda x: {"rules": "Regles", "llm": "LLM local"}[x],
                           help="Regles : rapide et deterministe (par defaut). LLM local : chaque citation est "
                                "verifiee, et la reponse est regeneree si une citation est invalide.")
    st.sidebar.caption("Avec un modele IA, l'analyse prend de 10 a 60 secondes.")
else:
    st.sidebar.caption("Ollama n'est pas lance : analyse 100 % deterministe (regles + detecteur photo). "
                       "Lancez `ollama serve` pour activer les options IA.")

claim = claims[cid]
key = (src_name, st.session_state.get("upload_path"), cid, arb, use_vlm, use_llm_x)
if st.session_state.get("run_key") != key:
    with st.spinner("Analyse du dossier : agents, auditeur, score de fraude, decision, verification des citations..."):
        st.session_state["run"] = run(claim, index(), Options(arbiter=arb, use_vlm=use_vlm,
                                                              use_llm_extraction=use_llm_x))
    st.session_state["run_key"] = key
res = st.session_state["run"]
dec, store = res.decision, res.store

# ------------------------------------------------------------------ verdict card
label, color = ROUTE[dec.route]
st.markdown(f"#### {dec.claim_id}")
st.markdown(
    f"<div class='vc-card' style='--vc:{color}'><p class='t'>{headline(dec)}</p>"
    f"<p class='s'>{subtitle(dec, store)}</p><div class='vc-chips'>{chip(label, color)}"
    f"{chip('Decision : ' + DECISION.get(dec.decision, dec.decision), '#3A4356')}"
    f"{chip(f'Risque de fraude {dec.fraud_score:.2f} ({RISK.get(dec.fraud_risk, dec.fraud_risk)})', '#3A4356')}"
    f"{chip(f'Confiance {dec.confidence:.2f}', '#3A4356')}</div></div>", unsafe_allow_html=True)
st.caption(f"Analyse en {res.latency_s * 1000:.0f} ms - {len(store.evidences)} preuves - "
           f"{res.model_calls} appel(s) a un modele IA - cout estime {res.est_cost_eur:.4f} EUR")

@st.fragment
def lie_test(dec, store, retrieval) -> None:
    """Falsify the decision like a hallucinating model would, then run it through the final gate.
    A fragment: clicking reruns only this block, so the page stays on the Decision tab."""
    with st.expander("Test anti-hallucination : et si le decideur mentait ?"):
        st.caption("On modifie volontairement la decision, comme le ferait un modele d'IA qui hallucine, "
                   "puis on la passe par le meme controle final que toutes les decisions (regles ou LLM).")
        lie = st.radio("Mensonge a injecter", ["invent", "amount"], horizontal=True,
                       format_func={"invent": "Citer une preuve qui n'existe pas",
                                    "amount": "Annoncer un montant que rien ne justifie"}.get)
        if not st.button("Lancer le test", type="primary"):
            return
        from vericlaim.orchestrator import guard
        bad = dec.model_copy(deep=True)
        if lie == "invent":
            bad.reasoning[0].citations.append("ev-photo-inventee-damage")
            bad.citations.append("ev-photo-inventee-damage")
            what = "l'etape 1 cite aussi une photo `ev-photo-inventee-damage` qui n'existe pas"
        else:
            bad.reasoning[-1].statement += " Montant eligible : 12 345 EUR."
            bad.eligible_amount_eur = 12345.0
            what = "la decision annonce **12 345 EUR a verser**, un montant qu'aucune preuve ne contient"
        checked, errs = guard(bad, store, index(), retrieval)
        blocking = [e for e in errs if e.startswith(("citation_invalid", "unsupported"))]
        l, r = st.columns(2)
        with l:
            st.markdown(f"**1. Decision falsifiee :** {what}.")
        with r:
            plain = []
            for e in blocking:
                m = re.search(r"evidence '([^']+)' not in EvidenceStore", e)
                if m:
                    plain.append(f"la preuve `{m.group(1)}` n'existe pas dans le dossier")
                elif "eligible amount" in e:
                    plain.append("le montant a verser ne decoule d'aucune etape du raisonnement")
                elif e.startswith("unsupported") and " states " in e:
                    nums = re.findall(r"\d+(?:\.\d+)?", e.split(" states ", 1)[1].split("not found")[0])
                    plain.append(", ".join(eur(float(n)) for n in nums) + " : aucune preuve citee ne contient ce chiffre")
                elif not e.startswith("citation_invalid: decision citations differ"):
                    plain.append(e.split(":", 1)[-1].strip())
            st.markdown("**2. Controle final :**\n" + "\n".join(f"- {x}" for x in dict.fromkeys(plain)))
            st.caption("Codes : " + ", ".join(sorted({e.split(":")[0] for e in blocking})))
        if blocking:
            st.success(f"**Bloque.** Avant : {ROUTE[dec.route][0]}"
                       + (f", {eur(dec.eligible_amount_eur)}" if dec.eligible_amount_eur else "")
                       + f". Apres : {ROUTE[checked.route][0]}, sans montant. "
                       "Une decision qui n'est pas verifiable n'est jamais appliquee.")
        else:
            st.error("Non bloque.")


tabs = st.tabs(["1. Dossier", "2. Specialistes", "3. Preuves", "4. Decision", "5. Revue humaine", "6. Evaluation"])

# ------------------------------------------------------------------ 1. dossier
with tabs[0]:
    c1, c2 = st.columns([1, 1])
    with c1:
        f = claim.form
        st.subheader("Declaration")
        st.markdown(f"> {f.get('description') or '*(pas de description)*'}")
        kv([("Date du sinistre", f.get("incident_date") or "manquante"),
            ("Declare le", (f.get("declared_at") or "-")[:10]),
            ("Montant declare", eur(f.get("estimated_amount_eur"))),
            ("Type declare", INCIDENT.get(f.get("incident_type"), f.get("incident_type") or "non precise")),
            *([("Lieu", f["location"])] if f.get("location") else [])])
        st.subheader("Police d'assurance")
        pol = claim.policy
        if not pol:
            st.error("Police introuvable")
        else:
            kv([("Police", pol.get("policy_id") or "-"),
                ("Garanties", ", ".join(COVERAGE.get(c, c) for c in pol.get("coverage") or []) or "aucune"),
                ("Franchise", eur(pol.get("deductible_eur"))),
                ("Validite", f"du {pol.get('effective_from') or '?'} au {pol.get('effective_to') or '?'}")])
        for i in claim.issues:
            st.error(f"{STATE.get(i.state.value, i.state.value)} : {i.message} {('(' + i.source_ref + ')') if i.source_ref else ''}")
        with st.expander("Donnees brutes (JSON)"):
            st.json({"form": f, "policy": pol})
    with c2:
        st.subheader("Pieces jointes")
        if not claim.attachments:
            st.info("Aucune piece jointe.")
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
                             caption="Cadres orange : dommages trouves par le detecteur (score >= 0,35)" if dets else None)
                except Exception:
                    st.warning("Image illisible.")
            elif a.path.suffix.lower() == ".txt":
                st.code(a.path.read_text(encoding="utf-8", errors="replace")[:1500], language=None)
            else:
                st.caption("PDF : le texte est extrait par l'agent document (onglet Specialistes).")
            if ev:
                at = ev.attributes
                kinds = ", ".join(DAMAGE.get(t, t) for t in at.get("damage_types") or [])
                seen = f"dommage {SEVERITY.get(at.get('severity'), '')}" if at.get("damaged") else "pas de dommage visible"
                st.caption(f"Analyse : {seen}{' (' + kinds + ')' if kinds else ''} - confiance {ev.confidence:.2f}")

# ------------------------------------------------------------------ 2. specialists
with tabs[1]:
    st.subheader("Etapes du traitement")
    st.caption("L'orchestrateur est du code deterministe : il lance les agents en parallele, les relance en cas "
               "d'echec et note le statut de chaque etape.")
    st.dataframe(pd.DataFrame([{"Etape": AGENT.get(s["stage"], s["stage"]), "Statut": STATUS.get(s["status"], s["status"]),
                                "Tentatives": s.get("attempts"), "Duree (ms)": round(s.get("latency_s", 0) * 1000, 1),
                                "Preuves": s.get("evidences"), "Incidents": len(s.get("issues") or [])}
                               for s in res.stages]), width="stretch", hide_index=True)
    for agent in ("form", "policy", "document", "image"):
        evs = [e for e in store.evidences if e.produced_by == agent]
        iss = [i for i in store.issues if i.agent == agent]
        with st.expander(f"{AGENT[agent]} : {len(evs)} preuve(s), {len(iss)} incident(s)", expanded=agent == "image"):
            for e in evs:
                st.markdown(f"- {e.claim}  \n  `{e.evidence_id}` - confiance {e.confidence:.2f}")
            for i in iss:
                st.warning(f"{STATE.get(i.state.value, i.state.value)} : {i.message} {('(' + i.source_ref + ')') if i.source_ref else ''}")
    st.subheader("Auditeur de coherence")
    clabel, ccolor = CONSISTENCY[store.consistency.status]
    st.markdown(chip(clabel, ccolor), unsafe_allow_html=True)
    if not store.consistency.details:
        st.caption("Aucune contradiction entre la declaration, le devis et les photos.")
    for fd in store.consistency.details:
        st.markdown(f"- **{SIGNAL.get(fd['code'], fd['code'])}** ({LEVEL.get(fd['level'], fd['level'])}) : "
                    f"{fd['message']}  \n  preuves : `{', '.join(fd['evidence_ids'])}`")

# ------------------------------------------------------------------ 3. evidence store
with tabs[2]:
    st.subheader("Toutes les preuves du dossier")
    st.caption("C'est tout ce que voit le decideur : il n'a jamais acces aux fichiers bruts. "
               "Chaque preuve a un identifiant, une source et une confiance (schema contracts/evidence-store.schema.json).")
    st.dataframe(pd.DataFrame([{"Identifiant": e.evidence_id, "Source": e.source_type, "Fichier / champ": e.source_ref,
                                "Ce que dit la preuve": e.claim, "Confiance": e.confidence,
                                "Agent": AGENT.get(e.produced_by, e.produced_by)}
                               for e in store.evidences]), width="stretch", hide_index=True)
    st.download_button("Telecharger les preuves (JSON)", store.model_dump_json(indent=1),
                       file_name=f"{dec.claim_id}-evidence-store.json")
    with st.expander("JSON complet"):
        st.json(json.loads(store.model_dump_json()))

# ------------------------------------------------------------------ 4. decision
with tabs[3]:
    lie_test(dec, store, res.retrieval)
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("En bref")
        why = reasons(dec.explanation)
        st.markdown(f"<div class='vc-card' style='--vc:{color}'><p class='t'>{headline(dec)}</p>"
                    + ("<ul class='s'>" + "".join(f"<li>{w}</li>" for w in why) + "</ul>" if len(why) > 1
                       else f"<p class='s'>{why[0] if why else dec.explanation}</p>") + "</div>", unsafe_allow_html=True)
        if res.validation_errors:
            st.error("Verification des citations : " + " ; ".join(res.validation_errors))
        else:
            st.success(f"Les {len(dec.citations)} citations ont ete verifiees : elles existent, sont bien formees, "
                       "et chaque chiffre correspond a la preuve citee.")
        st.subheader(f"Raisonnement detaille ({'regles' if dec.arbiter == 'rules' else 'LLM local'})")
        for n, s in enumerate(dec.reasoning, 1):
            st.markdown(f"**{n}.** {s.statement}")
            for c in s.citations:
                if c.startswith("ev-"):
                    e = store.get(c)
                    st.caption(f"↳ `{c}` : {e.claim if e else 'INTROUVABLE'}")
                else:
                    cl = index().get(c)
                    st.caption(f"↳ clause `{c}` {cl.title if cl else 'INTROUVABLE'} : {cl.text if cl else ''}")
    with c2:
        st.subheader("Chiffres")
        kv([("Montant eligible", eur(dec.eligible_amount_eur)), ("Confiance", f"{dec.confidence:.2f}"),
            ("Score de fraude", f"{dec.fraud_score:.2f} ({RISK.get(dec.fraud_risk, dec.fraud_risk)})")])
        st.caption("Le score de fraude est un signal, pas une preuve (clause C-04). "
                   "A partir de 0,50 : revue fraude ; de 0,20 a 0,50 : revue humaine.")
        if store.fraud.details:
            st.markdown("**Signaux de fraude**")
            for d in store.fraud.details:
                st.markdown(f"- **{SIGNAL.get(d.code, d.code)}** (poids {d.weight:.2f})  \n  {d.description}")
        if dec.error_states:
            st.warning("Etats : " + ", ".join(STATE.get(e.value, e.value) for e in dec.error_states))
        st.subheader("Projet de lettre au client")
        st.text(res.letter)
        st.download_button("Decision complete (JSON)", json.dumps(res.to_dict(), indent=1, ensure_ascii=False),
                           file_name=f"{dec.claim_id}-decision.json")

# ------------------------------------------------------------------ 5. human review
with tabs[4]:
    st.subheader("Revue par un gestionnaire")
    if dec.route == "automatic":
        st.info("Ce dossier a ete decide automatiquement. Un gestionnaire peut quand meme le contre-verifier.")
    else:
        st.warning(f"Dossier en file '{ROUTE[dec.route][0]}'. Motifs : " + " ".join(reasons(dec.explanation)))
    finals = {"covered": "Couvert", "not_covered": "Non couvert", "request_documents": "Demander des pieces",
              "escalate_fraud_unit": "Transmettre a la cellule fraude"}
    with st.form("review"):
        reviewer = st.text_input("Gestionnaire", value="gestionnaire-1")
        final = st.selectbox("Decision finale", list(finals), format_func=finals.get)
        amount = st.number_input("Montant accorde (EUR)", value=float(dec.eligible_amount_eur or 0.0), step=10.0)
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
                st.success("Revue enregistree (results/reviews.jsonl) : la piste d'audit garde la decision du "
                           "systeme et celle du gestionnaire.")
    if REVIEWS.exists():
        st.markdown("**Revues enregistrees**")
        st.dataframe(pd.read_json(REVIEWS, lines=True), width="stretch", hide_index=True)

# ------------------------------------------------------------------ 6. evaluation
with tabs[5]:
    avail = {k: v for k, v in EVAL_SETS.items() if (RESULTS / v / "metrics.json").exists()}
    if not avail:
        st.info("Lancer : python -m eval.run_eval --split test --perturb")
    else:
        choice = st.radio("Jeu evalue", list(avail), horizontal=True,
                          help="Test : 200 dossiers jamais utilises pour regler le systeme, evalues une seule fois.")
        m = json.loads((RESULTS / avail[choice] / "metrics.json").read_text(encoding="utf-8"))
        k = st.columns(3) + st.columns(3)
        k[0].metric("Decision et routage exacts", f"{m['decision_route_accuracy']:.1%}")
        k[1].metric("Precision des decisions auto", f"{m['automatic_precision']:.1%}")
        k[2].metric("Fraude : precision / rappel", f"{m['fraud']['precision']:.2f} / {m['fraud']['recall']:.2f}")
        k[3].metric("Citations invalides", m["traceability"]["decisions_with_invalid_citation"])
        k[4].metric("Taux de revue", f"{m['human_or_fraud_review_rate']:.0%}",
                    help=f"Attendu : {m.get('expected_review_rate', 0):.0%}")
        k[5].metric("Temps par dossier (p95)", f"{m['operations']['latency_p95_s'] * 1000:.0f} ms")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Exactitude par type de dossier**")
            st.bar_chart(pd.Series({SCENARIO.get(kk, kk): v["accuracy"] for kk, v in m["per_scenario"].items()}),
                         horizontal=True)
            st.markdown("**Routage** (lignes : attendu, colonnes : obtenu)")
            st.dataframe(pd.DataFrame(m["route_confusion"]).T.rename(index=lambda r: ROUTE[r][0],
                                                                     columns=lambda r: ROUTE[r][0]), width="stretch")
        with c2:
            st.markdown("**Scores de fraude** : dossiers frauduleux vs legitimes")
            h = m["fraud"]["score_histogram"]
            bins = sorted({float(x) for x in list(h["fraud"]) + list(h["legit"])})
            st.bar_chart(pd.DataFrame({"fraude": [h["fraud"].get(str(b), 0) for b in bins],
                                       "legitime": [h["legit"].get(str(b), 0) for b in bins]},
                                      index=[f"{b:.1f}" for b in bins]))
            if "perturbations" in m:
                st.markdown("**Dossiers abimes** (photo floue, devis illisible...) : sortie expliquee, jamais un crash")
                st.dataframe(pd.DataFrame({kk: {"traites": f"{v['handled_rate']:.0%}", "crashs": v["crashes"]}
                                           for kk, v in m["perturbations"].items()}).T, width="stretch")
        with st.expander(f"Erreurs ({len(m['errors'])})"):
            st.dataframe(pd.DataFrame(m["errors"]), width="stretch", hide_index=True)
