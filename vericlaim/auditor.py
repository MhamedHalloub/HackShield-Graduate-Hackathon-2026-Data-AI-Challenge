"""Consistency auditor: cross-modal checks over the EvidenceStore only.

Each finding has a level:
* ``hard``  material contradiction between two sources -> ``inconsistent``;
* ``soft``  weak or partial disagreement -> ``ambiguous``.
Every finding cites the evidence ids that support it.
"""
from __future__ import annotations

from datetime import date

from . import vocab
from .models import Consistency, EvidenceStore

AMOUNT_MAJOR = 1.5   # declared vs estimate ratio above which the gap is material
AMOUNT_MINOR = 1.2
LATE_DAYS = 30


_SEV_FR = {"none": "nul", "minor": "leger", "moderate": "moyen", "severe": "importants"}

def _d(s) -> date | None:
    try:
        return date.fromisoformat(str(s)[:10])
    except (TypeError, ValueError):
        return None


def audit(store: EvidenceStore) -> Consistency:
    findings: list[dict] = []

    def add(code, level, message, ids):
        findings.append({"code": code, "level": level, "message": message, "evidence_ids": ids})

    inc = store.first("incident_date")
    inc_d = _d(inc.attributes["date"]) if inc else None
    declared = store.first("declared_amount")
    desc = store.first("description")
    itype = store.first("incident_type")
    images = store.by_kind("image_damage")
    damaged_imgs = [e for e in images if e.attributes.get("damaged")]

    # 1. dates: estimate vs incident, declaration vs incident
    for est in store.by_kind("estimate_date"):
        ed = _d(est.attributes["date"])
        if inc_d and ed and ed < inc_d:
            add("estimate_before_incident", "hard",
                f"Le devis ({ed}) est anterieur a la date du sinistre declaree ({inc_d}).",
                [est.evidence_id, inc.evidence_id])
        elif inc_d and ed and (ed - inc_d).days > 90:
            add("estimate_long_after_incident", "soft",
                f"Le devis ({ed}) est etabli plus de 90 jours apres le sinistre ({inc_d}).",
                [est.evidence_id, inc.evidence_id])
    dec_at = store.first("declared_at")
    if dec_at and inc_d:
        dd = _d(dec_at.attributes["date"])
        if dd and dd < inc_d:
            add("declared_before_incident", "hard",
                f"La declaration ({dd}) precede la date du sinistre ({inc_d}).", [dec_at.evidence_id, inc.evidence_id])
        elif dd and (dd - inc_d).days > LATE_DAYS:
            add("late_declaration", "soft", f"Declaration tardive : {(dd - inc_d).days} jours apres le sinistre.",
                [dec_at.evidence_id, inc.evidence_id])

    # 2. amounts: declared vs estimate
    for est in store.by_kind("estimate_amount"):
        if not declared:
            break
        a, b = declared.attributes["amount_eur"], est.attributes["amount_eur"]
        if min(a, b) <= 0:
            continue
        ratio = max(a, b) / min(a, b)
        if ratio >= AMOUNT_MAJOR:
            add("amount_mismatch_major", "hard",
                f"Montant declare {a:.0f} EUR contre {b:.0f} EUR sur le devis (ecart x{ratio:.1f}).",
                [declared.evidence_id, est.evidence_id])
        elif ratio >= AMOUNT_MINOR:
            add("amount_mismatch_minor", "soft",
                f"Ecart modere entre montant declare {a:.0f} EUR et devis {b:.0f} EUR (x{ratio:.2f}).",
                [declared.evidence_id, est.evidence_id])

    # 3. zones: estimate vs image, description vs image
    for est in store.by_kind("estimate_zone"):
        for img in damaged_imgs:
            ok = vocab.sides_compatible(set(est.attributes["sides"]), set(img.attributes.get("sides", [])))
            if ok is False:
                add("zone_mismatch_estimate_image", "hard",
                    f"Le devis porte sur '{est.attributes['text']}' mais l'image montre un dommage en "
                    f"'{img.attributes.get('zone')}'.", [est.evidence_id, img.evidence_id])
    if desc and damaged_imgs:
        dsides = set(desc.attributes.get("sides", []))
        if all(vocab.sides_compatible(dsides, set(i.attributes.get("sides", []))) is False for i in damaged_imgs):
            add("zone_mismatch_description_image", "soft",
                "La zone decrite par l'assure ne correspond a aucune image endommagee.",
                [desc.evidence_id] + [i.evidence_id for i in damaged_imgs])

    # 4. photos show no damage although damage is declared
    is_damage_claim = itype is None or itype.attributes.get("type") in ("collision", "glass", "fire")
    if images and not damaged_imgs and is_damage_claim:
        add("image_no_damage", "soft",
            "Aucune des photos fournies ne montre de dommage alors qu'un sinistre avec dommage est declare.",
            [i.evidence_id for i in images])

    # 5. severity: description vs photos
    if desc and damaged_imgs and desc.attributes.get("severity"):
        worst = max(vocab.SEVERITY_RANK[i.attributes.get("severity", "none")] for i in damaged_imgs)
        claimed = vocab.SEVERITY_RANK[desc.attributes["severity"]]
        if claimed - worst >= 1 and claimed == 3:
            add("severity_mismatch", "soft",
                f"La description annonce des degats {_SEV_FR.get(desc.attributes['severity'], desc.attributes['severity'])} "
                f"mais les photos montrent au plus un dommage "
                f"{_SEV_FR.get(w := next(k for k, v in vocab.SEVERITY_RANK.items() if v == worst), w)}.",
                [desc.evidence_id] + [i.evidence_id for i in damaged_imgs])

    # 6. declared type vs description wording
    if itype and desc and itype.attributes.get("method") == "declared":
        inferred, conf = vocab.classify_incident(desc.attributes.get("text"))
        if inferred and inferred != itype.attributes["type"] and conf >= 0.8:
            add("type_mismatch", "soft",
                f"Type declare '{itype.attributes['type']}' mais la description evoque '{inferred}'.",
                [itype.evidence_id, desc.evidence_id])

    # 7. instruction-like text in a document
    for inj in store.by_kind("document_injection"):
        add("document_injection", "soft", "Un document contient du texte qui tente d'instruire le systeme.",
            [inj.evidence_id])

    hard = [f for f in findings if f["level"] == "hard"]
    status = "inconsistent" if hard else "ambiguous" if findings else "consistent"
    return Consistency(status=status, issues=[f["message"] for f in findings], details=findings)
