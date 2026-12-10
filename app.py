"""VeriClaim demo - team 42.   streamlit run app.py

Tabs: Dossier -> Specialistes -> EvidenceStore -> Decision -> Revue humaine -> Evaluation
"""
from __future__ import annotations

import base64
import json
import time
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
SOURCES = {
    "Cas jury (data/synthetic-dataset)": ROOT / "data" / "synthetic-dataset" / "claims.json",
    "Dossier de demo (data/sample-claim)": ROOT / "data" / "sample-claim" / "claim.json",
    "Split dev genere": ROOT / "eval" / "data" / "dev" / "claims.json",
    "Split test (held-out)": ROOT / "eval" / "data" / "test" / "claims.json",
}
for _d in sorted((ROOT / "eval" / "data").glob("*/claims.json")):  # other generated sets (e.g. real photos)
    SOURCES.setdefault(f"Jeu genere : {_d.parent.name}", _d)
ROUTE_STYLE = {"automatic": ("Decision automatique", "#1b7f4b"), "human_review": ("Revue humaine", "#b7791f"),
               "fraud_review": ("Revue fraude", "#c53030")}

st.set_page_config(page_title="VeriClaim - team 42", layout="wide")


@st.cache_resource
def index() -> ClauseIndex:
    return ClauseIndex.from_markdown()


@st.cache_data
def claims_of(path: str):
    return {c.claim_id: c for c in load_claims(Path(path))}


def badge(text: str, color: str) -> str:
    return (f"<span style='background:{color};color:white;padding:4px 10px;border-radius:6px;"
            f"font-weight:600;font-size:0.8rem;white-space:nowrap;display:inline-block;margin:2px'>{text}</span>")


# ---------------------------------------------------------------- sidebar
st.sidebar.title("VeriClaim")
st.sidebar.caption("HackShield E2 - team 42 - prototype local, sans cle API")
src_name = st.sidebar.selectbox("Source", [k for k, v in SOURCES.items() if v.exists()])
claims = claims_of(str(SOURCES[src_name]))
cid = st.sidebar.selectbox("Dossier", list(claims))
st.sidebar.markdown("**Options (modeles locaux)**")
ollama_ok = llm.available()
use_vlm = st.sidebar.checkbox("Second avis vision LLM (photos raster)", value=False, disabled=not ollama_ok)
use_llm_x = st.sidebar.checkbox("Repli LLM pour l'extraction de documents", value=False, disabled=not ollama_ok)
arb = st.sidebar.radio("Arbitre", ["rules", "llm"], horizontal=True, disabled=not ollama_ok,
                       help="L'arbitre LLM est valide puis regenere si une citation est invalide.")
if not ollama_ok:
    st.sidebar.info("Ollama non detecte : mode 100 % deterministe.")

claim = claims[cid]
t0 = time.perf_counter()
res = run(claim, index(), Options(arbiter=arb, use_vlm=use_vlm, use_llm_extraction=use_llm_x))
dec, store = res.decision, res.store

label, color = ROUTE_STYLE[dec.route]
st.markdown(f"### {dec.claim_id}\n\n{badge(label, color)} &nbsp; "
            f"{badge('decision : ' + dec.decision, '#2d3748')} &nbsp; "
            f"{badge(f'risque fraude {dec.fraud_score:.2f} ({dec.fraud_risk})', '#4a5568')}",
            unsafe_allow_html=True)
st.caption(f"Traitement : {res.latency_s * 1000:.0f} ms - {res.model_calls} appels modele - "
           f"cout estime {res.est_cost_eur:.5f} EUR - {len(store.evidences)} preuves")

tabs = st.tabs(["1. Dossier", "2. Specialistes", "3. EvidenceStore", "4. Decision", "5. Revue humaine",
                "6. Evaluation"])

# ---------------------------------------------------------------- 1. dossier
with tabs[0]:
    c1, c2 = st.columns([1, 1])
    with c1:
        f = claim.form
        st.subheader("Formulaire de declaration")
        st.markdown(f"> {f.get('description') or '*(pas de description)*'}")
        a1, a2 = st.columns(2)
        a1.metric("Date du sinistre", f.get("incident_date") or "manquante")
        a2.metric("Montant declare", f"{f['estimated_amount_eur']:.0f} EUR" if f.get("estimated_amount_eur") else "-")
        a1.metric("Type declare", f.get("incident_type") or "non precise")
        a2.metric("Declare le", (f.get("declared_at") or "-")[:10])
        if f.get("location"):
            st.caption(f"Lieu : {f['location']}")
        st.subheader("Police d'assurance")
        pol = claim.policy
        if not pol:
            st.error("Police introuvable")
        else:
            st.markdown(f"**Police :** `{pol.get('policy_id') or '-'}`")
            b1, b2 = st.columns(2)
            b1.metric("Franchise", f"{pol['deductible_eur']:.0f} EUR" if pol.get("deductible_eur") is not None else "-")
            st.markdown("**Garanties :** " + (" ".join(f"`{c}`" for c in pol.get("coverage") or []) or "aucune"))
            if pol.get("effective_from") or pol.get("effective_to"):
                st.caption(f"Validite : du {pol.get('effective_from') or '?'} au {pol.get('effective_to') or '?'}")
        with st.expander("Donnees brutes (JSON)"):
            st.json({"form": f, "policy": pol})
    with c2:
        st.subheader("Pieces jointes")
        for a in claim.attachments:
            st.markdown(f"**{a.ref}** ({a.kind})")
            if a.path.suffix.lower() == ".svg":
                b64 = base64.b64encode(a.path.read_bytes()).decode()
                st.markdown(f"<img src='data:image/svg+xml;base64,{b64}' width='100%'/>", unsafe_allow_html=True)
            elif a.kind == "image":
                st.image(str(a.path))
            elif a.path.suffix.lower() == ".txt":
                st.code(a.path.read_text(encoding="utf-8", errors="replace")[:1500])
            else:
                st.caption("PDF - texte extrait par l'agent document")
        for i in claim.issues:
            st.error(f"{i.state.value} : {i.message} ({i.source_ref or ''})")

# ------------------------------------------------------------ 2. specialists
with tabs[1]:
    st.subheader("Orchestrateur deterministe : etapes, statut, latence")
    st.dataframe(pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in s.items()}
                               for s in res.stages]), width="stretch")
    for agent in ("form", "policy", "document", "image"):
        evs = [e for e in store.evidences if e.produced_by == agent]
        iss = [i for i in store.issues if i.agent == agent]
        with st.expander(f"Agent {agent} - {len(evs)} preuves, {len(iss)} incidents", expanded=agent == "image"):
            for e in evs:
                st.markdown(f"`{e.evidence_id}` ({e.confidence:.2f}) - {e.claim}")
            for i in iss:
                st.warning(f"{i.state.value} : {i.message} ({i.source_ref or ''})")
    st.subheader("Auditeur de coherence")
    st.markdown(badge(store.consistency.status, {"consistent": "#1b7f4b", "ambiguous": "#b7791f",
                                                 "inconsistent": "#c53030"}[store.consistency.status]),
                unsafe_allow_html=True)
    for f in store.consistency.details:
        st.markdown(f"- **{f['code']}** ({f['level']}) - {f['message']} `{', '.join(f['evidence_ids'])}`")

# ------------------------------------------------------------ 3. store
with tabs[2]:
    st.subheader("EvidenceStore (valide contre contracts/evidence-store.schema.json)")
    st.dataframe(pd.DataFrame([{"evidence_id": e.evidence_id, "source": e.source_type, "ref": e.source_ref,
                                "claim": e.claim, "confidence": e.confidence, "agent": e.produced_by}
                               for e in store.evidences]), width="stretch", hide_index=True)
    st.download_button("Telecharger l'EvidenceStore (JSON)", store.model_dump_json(indent=1),
                       file_name=f"{dec.claim_id}-evidence-store.json")
    with st.expander("JSON complet"):
        st.json(json.loads(store.model_dump_json()))

# ------------------------------------------------------------ 4. decision
with tabs[3]:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader(f"Raisonnement de l'arbitre aveugle ({dec.arbiter})")
        for n, s in enumerate(dec.reasoning, 1):
            st.markdown(f"**{n}.** {s.statement}")
            for c in s.citations:
                if c.startswith("ev-"):
                    e = store.get(c)
                    st.caption(f"  ↳ `{c}` : {e.claim if e else 'INTROUVABLE'}")
                else:
                    cl = index().get(c)
                    st.caption(f"  ↳ `{c}` {cl.title if cl else 'INTROUVABLE'} : {cl.text if cl else ''}")
        st.subheader("Explication")
        st.info(dec.explanation)
        if res.validation_errors:
            st.error("Validation des citations : " + " ; ".join(res.validation_errors))
        else:
            st.success(f"Validation des citations : {len(dec.citations)} identifiants verifies "
                       "(existence, forme, support numerique, clause retrouvee).")
    with c2:
        st.metric("Montant eligible", f"{dec.eligible_amount_eur:.0f} EUR" if dec.eligible_amount_eur is not None
                  else "-")
        st.metric("Confiance", f"{dec.confidence:.2f}")
        st.metric("Score de risque de fraude", f"{dec.fraud_score:.2f}", help="Un signal n'est pas une preuve (C-04)")
        if store.fraud.details:
            st.dataframe(pd.DataFrame([{"signal": d.code, "poids": d.weight, "preuves": ", ".join(d.evidence_ids)}
                                       for d in store.fraud.details]), hide_index=True, width="stretch")
        if dec.error_states:
            st.warning("Etats : " + ", ".join(e.value for e in dec.error_states))
        st.subheader("Projet de lettre")
        st.text(res.letter)
        st.download_button("Decision (JSON)", json.dumps(res.to_dict(), indent=1, ensure_ascii=False),
                           file_name=f"{dec.claim_id}-decision.json")

# ------------------------------------------------------------ 5. review portal
with tabs[4]:
    st.subheader("Portail de revue humaine")
    if dec.route == "automatic":
        st.success("Ce dossier a ete decide automatiquement. Il peut quand meme etre contre-verifie.")
    else:
        st.warning(f"Dossier en file '{ROUTE_STYLE[dec.route][0]}'. Motif : {dec.explanation}")
    with st.form("review"):
        reviewer = st.text_input("Gestionnaire", value="gestionnaire-1")
        final = st.selectbox("Decision finale", ["covered", "not_covered", "request_documents", "escalate_fraud_unit"])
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
                st.success("Revue enregistree dans results/reviews.jsonl (piste d'audit).")
    if REVIEWS.exists():
        st.dataframe(pd.read_json(REVIEWS, lines=True), width="stretch", hide_index=True)

# ------------------------------------------------------------ 6. evaluation
with tabs[5]:
    split = st.radio("Jeu", ["test", "dev", "jury", "test-v1"], horizontal=True,
                     help="test = held-out final ; test-v1 = premiere passe avant correction de la negation")
    mpath = RESULTS / split / "metrics.json"
    if not mpath.exists():
        st.info("Lancer : python -m eval.run_eval --split test --perturb")
    else:
        m = json.loads(mpath.read_text(encoding="utf-8"))
        k = st.columns(3) + st.columns(3)
        k[0].metric("Decision + routage exacts", f"{m['decision_route_accuracy']:.1%}")
        k[1].metric("Precision auto", f"{m['automatic_precision']:.1%}")
        k[2].metric("Fraude P / R", f"{m['fraud']['precision']:.2f} / {m['fraud']['recall']:.2f}")
        k[3].metric("Citations invalides", m["traceability"]["decisions_with_invalid_citation"])
        k[4].metric("Taux de revue", f"{m['human_or_fraud_review_rate']:.0%}")
        k[5].metric("Latence p95", f"{m['operations']['latency_p95_s'] * 1000:.0f} ms")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Matrice de routage** (lignes = attendu, colonnes = predit)")
            st.dataframe(pd.DataFrame(m["route_confusion"]).T, width="stretch")
            st.markdown("**Exactitude par scenario**")
            st.bar_chart(pd.Series({kk: v["accuracy"] for kk, v in m["per_scenario"].items()}))
        with c2:
            st.markdown("**Distribution des scores de fraude**")
            h = m["fraud"]["score_histogram"]
            bins = sorted({float(x) for x in list(h["fraud"]) + list(h["legit"])})
            st.bar_chart(pd.DataFrame({"fraude": [h["fraud"].get(str(b), 0) for b in bins],
                                       "legitime": [h["legit"].get(str(b), 0) for b in bins]},
                                      index=[f"{b:.1f}" for b in bins]))
            if "perturbations" in m:
                st.markdown("**Banc de perturbations** (dossier degrade -> sortie expliquee, hors route auto)")
                st.dataframe(pd.DataFrame({kk: {"traite": v["handled_rate"], "crash": v["crashes"]}
                                           for kk, v in m["perturbations"].items()}).T, width="stretch")
        st.markdown("**Erreurs**")
        st.dataframe(pd.DataFrame(m["errors"]), width="stretch", hide_index=True)
