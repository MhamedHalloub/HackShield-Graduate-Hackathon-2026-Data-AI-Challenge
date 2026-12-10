"""Small bilingual (FR/EN) vocabulary for vehicle zones, parts and incident types.

Used to put text from different modalities (form description, repair
estimate, image findings) onto the same canonical scale so they can be
cross-checked.
"""
from __future__ import annotations

import re
import unicodedata

SIDES = {
    "left": ["gauche", "left", "conducteur", "driver side"],
    "right": ["droite", "droit", "right", "passager", "passenger side"],
    "front": ["avant", "front", "frontal", "face", "capot", "hood", "pare-chocs avant", "front bumper"],
    "rear": ["arriere", "rear", "back", "coffre", "trunk", "hayon", "tailgate"],
    "lateral": ["lateral", "laterale", "side", "flanc", "cote"],
}

PARTS = {
    "door": ["portiere", "porte", "door"],
    "wing": ["aile", "fender", "wing"],
    "bumper": ["pare-chocs", "pare-choc", "bumper"],
    "hood": ["capot", "hood", "bonnet"],
    "trunk": ["coffre", "trunk", "hayon", "tailgate"],
    "glass": ["pare-brise", "windshield", "windscreen", "vitre", "glass", "window"],
    "mirror": ["retroviseur", "mirror"],
    "wheel": ["roue", "jante", "wheel", "rim", "pneu", "tire", "tyre"],
    "light": ["phare", "feu", "headlight", "lamp", "light"],
    "engine": ["moteur", "engine", "boite de vitesse", "gearbox", "transmission"],
}

INCIDENT_TYPES = {
    "collision": ["collision", "choc", "impact", "accrochage", "heurt", "crash", "accident",
                  "manoeuvre", "stationnement", "parking", "rear-ended", "percute", "hit", "scraped", "scrape",
                  "eraflure", "raye", "rayure", "dent", "bosse", "embouti", "accroche", "struck", "bumped"],
    "mechanical_failure": ["panne", "failure", "breakdown", "moteur", "engine", "mechanical",
                           "mecanique", "casse moteur", "boite de vitesse", "gearbox"],
    "theft": ["vol", "theft", "stolen", "vole"],
    "glass": ["bris de glace", "pare-brise", "windshield", "windscreen"],
    "fire": ["incendie", "fire", "feu", "brule"],
}

INCIDENT_TO_COVERAGE = {
    "collision": "collision_damage",
    "theft": "theft",
    "glass": "glass",
    "fire": "fire",
    "mechanical_failure": None,  # never covered by collision_damage (clause C-02)
}

SEVERITY_WORDS = {
    "severe": ["major", "majeur", "importants", "important", "severe", "grave", "total", "lourd", "heavy"],
    "moderate": ["moderate", "modere", "moyen"],
    "minor": ["minor", "mineur", "leger", "low speed", "faible vitesse", "small", "petit", "scratch", "rayure"],
}

SEVERITY_RANK = {"none": 0, "minor": 1, "moderate": 2, "severe": 3}


def fold(text: str | None) -> str:
    """Lowercase + strip accents."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in t if not unicodedata.combining(c)).lower()


def _hits(text: str, table: dict[str, list[str]]) -> list[str]:
    t = fold(text)
    out = []
    for key, words in table.items():
        if any(re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t) for w in words):
            out.append(key)
    return out


def sides(text: str | None) -> set[str]:
    return set(_hits(text or "", SIDES))


def parts(text: str | None) -> set[str]:
    return set(_hits(text or "", PARTS))


def severity_words(text: str | None) -> str | None:
    found = _hits(text or "", SEVERITY_WORDS)
    for level in ("severe", "moderate", "minor"):
        if level in found:
            return level
    return None


NEGATION = r"(?:sans|aucun(?:e)?|pas d'|pas de|without|no|not|non|never|jamais)\s+(?:an?\s+|une?\s+|de\s+)?"


def strip_negated(text: str) -> str:
    """Remove negated mentions ("sans collision", "no accident") before matching:
    negation is where keyword matching on legal/claims text usually breaks."""
    t = fold(text)
    words = sorted({w for ws in INCIDENT_TYPES.values() for w in ws}, key=len, reverse=True)
    return re.sub(NEGATION + "(" + "|".join(map(re.escape, words)) + r")\b", " ", t)


def classify_incident(text: str | None) -> tuple[str | None, float]:
    """Keyword zero-shot-style classifier, negation-aware. Returns (type, confidence)."""
    found = _hits(strip_negated(text or ""), INCIDENT_TYPES)
    if not found:
        return None, 0.0
    # mechanical wording without any collision wording is a strong signal
    if "mechanical_failure" in found and "collision" not in found:
        return "mechanical_failure", 0.85
    if len(found) == 1:
        return found[0], 0.8
    order = ["collision", "theft", "glass", "fire", "mechanical_failure"]
    best = next(k for k in order if k in found)
    return best, 0.6


def sides_compatible(a: set[str], b: set[str]) -> bool | None:
    """True/False when both sets carry side information, None when unknown.

    "lateral" matches left or right. Front/rear can co-occur with left/right
    (e.g. "avant gauche"), so we only flag clear contradictions.
    """
    if not a or not b:
        return None
    lr_a, lr_b = a & {"left", "right"}, b & {"left", "right"}
    # left/right axis decides when both sides carry it ("avant droite" vs "avant gauche" = contradiction)
    if lr_a and lr_b:
        return bool(lr_a & lr_b)
    lat = {"left", "right", "lateral"}
    if (a & lat) and (b & lat):  # generic "lateral" vs left/right
        return True
    fr_a, fr_b = a & {"front", "rear"}, b & {"front", "rear"}
    if fr_a and fr_b and not (a & lat) and not (b & lat):
        return bool(fr_a & fr_b)
    return None  # e.g. "front bumper" vs "front left wing": plausible, do not flag
