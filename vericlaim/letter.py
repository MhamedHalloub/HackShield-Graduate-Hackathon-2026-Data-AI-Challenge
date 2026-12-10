"""Output writer: draft letter generated from the DecisionRecord only."""
from __future__ import annotations

from .models import DecisionRecord

HEAD = "VeriClaim Mutual (assureur fictif) - Projet de lettre - Dossier {cid}\n\nMadame, Monsieur,\n\n"
FOOT = ("\n\nReferences de la decision : {cites}.\n"
        "Ce projet de lettre est genere automatiquement et doit etre valide avant envoi.\n")


def draft(rec: DecisionRecord) -> str:
    if rec.route == "automatic" and rec.decision == "covered":
        body = (f"Nous avons le plaisir de vous informer que votre sinistre est pris en charge. "
                f"Le montant de l'indemnisation s'eleve a {rec.eligible_amount_eur:.2f} EUR, "
                f"apres application de la franchise prevue a votre contrat.")
    elif rec.route == "automatic" and rec.decision == "not_covered":
        body = ("Apres examen de votre dossier, nous sommes au regret de vous informer que ce sinistre n'est pas "
                f"couvert par votre contrat. Motif : {rec.explanation}")
    elif rec.route == "fraud_review":
        body = ("Votre dossier necessite des verifications complementaires avant toute decision. Un gestionnaire "
                "va examiner les pieces transmises et pourra vous contacter. Cette etape est habituelle et ne "
                "prejuge pas de la decision finale.")
    else:
        body = ("Votre dossier est en cours d'examen par un gestionnaire. "
                "Certaines pieces doivent etre completees ou verifiees : " + rec.explanation)
    return HEAD.format(cid=rec.claim_id) + body + FOOT.format(cites=", ".join(rec.citations))
