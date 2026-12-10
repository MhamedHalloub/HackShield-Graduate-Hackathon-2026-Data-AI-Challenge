"""Image agent: damage assessment on claim photos.

Backends, chosen per file by a deterministic rule (never by a model):

* ``svg-vector``  synthetic SVG illustrations from the starter kit. The agent
  analyses the vector geometry (damage-marker shapes, their area relative to
  the vehicle body) and the embedded annotation layer (title/desc/text).
* ``yolo-vehide`` raster photos -> YOLOv8 model fine-tuned on VehiDE
  (``models/vehide-yolo.pt``), damage classes + boxes -> zone & severity.
* ``vlm``         optional second opinion with a local vision LLM (Ollama),
  JSON output validated, regenerated if invalid.

A quality gate runs first on raster images (decode, resolution, blur) and
returns ``low_quality`` instead of guessing.
"""
from __future__ import annotations

import json

import os
import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .. import llm, vocab
from ..ingest import Attachment, ClaimFile
from ..models import AgentIssue, ErrorState, Evidence
from .base import AgentResult, slug

ROOT = Path(__file__).resolve().parents[2]
YOLO_WEIGHTS = Path(os.environ.get("VERICLAIM_YOLO", ROOT / "models" / "vehide-yolo.pt"))
NS = {"svg": "http://www.w3.org/2000/svg"}

# VehiDE class names (Vietnamese) -> English damage type
VEHIDE_CLASSES = {
    "mat_bo_phan": "missing_part", "rach": "tear", "mop_lom": "dent", "tray_son": "scratch",
    "thung": "puncture", "be_den": "broken_light", "vo_kinh": "broken_glass",
}


# --------------------------------------------------------------------------- SVG
def _bbox(points: list[float]) -> tuple[float, float, float, float] | None:
    xs, ys = points[0::2], points[1::2]
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _path_bbox(el: ET.Element) -> tuple[float, float, float, float] | None:
    tag = el.tag.split("}")[-1]
    if tag == "rect":
        x, y = float(el.get("x", 0)), float(el.get("y", 0))
        return x, y, x + float(el.get("width", 0)), y + float(el.get("height", 0))
    if tag in ("circle", "ellipse"):
        cx, cy = float(el.get("cx", 0)), float(el.get("cy", 0))
        rx = float(el.get("r", el.get("rx", 0)))
        ry = float(el.get("r", el.get("ry", 0)))
        return cx - rx, cy - ry, cx + rx, cy + ry
    if tag == "path":
        d = el.get("d", "")
        if re.search(r"[a-z]", re.sub(r"[eE]", "", d)):  # relative commands: skip geometry
            nums = []
        else:
            nums = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", d)]
        return _bbox(nums) if len(nums) >= 4 else None
    return None


def _is_damage_marker(el: ET.Element) -> bool:
    fill = (el.get("fill") or "").lower()
    m = re.fullmatch(r"#([0-9a-f]{6})", fill)
    if not m:
        return False
    r, g, b = (int(m.group(1)[i:i + 2], 16) for i in (0, 2, 4))
    return r > 170 and g < 120 and b < 120


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def analyse_svg(path: Path) -> dict:
    tree = ET.parse(path)
    root = tree.getroot()
    texts = []
    for tag in ("title", "desc", "text"):
        texts += ["".join(e.itertext()) for e in root.iter(f"{{{NS['svg']}}}{tag}")]
    text = " ".join(t.strip() for t in texts if t.strip())
    shapes = [e for e in root.iter() if e.tag.split("}")[-1] in ("path", "rect", "circle", "ellipse")]
    canvas = (float(root.get("width", 1200)), float(root.get("height", 700)))
    body = None
    for e in shapes:  # largest stroked shape that is not the background = vehicle body
        b = _path_bbox(e)
        if b and e.get("stroke") and _area(b) < 0.9 * canvas[0] * canvas[1]:
            if body is None or _area(b) > _area(body):
                body = b
    markers = [b for e in shapes if _is_damage_marker(e) and (b := _path_bbox(e))]
    ratio = sum(_area(b) for b in markers) / _area(body) if body and markers else 0.0
    folded = vocab.fold(text)
    says_no_damage = bool(re.search(r"(aucun|sans|no|without|intact)[^.]{0,30}(dommage|damage)|intact", folded))
    damaged = bool(markers) and not says_no_damage
    if not markers and not says_no_damage:
        damaged = bool(re.search(r"dommage|damage|degat|choc", folded))
    if not damaged:
        severity = "none"
    elif ratio == 0:
        severity = vocab.severity_words(text) or "moderate"
    else:
        severity = "minor" if ratio < 0.04 else "moderate" if ratio < 0.15 else "severe"
    zone_match = re.search(r"(?:zone a analyser|zone)\s*:\s*([^.<]+)", folded)
    zone_text = zone_match.group(1).strip() if zone_match else text
    if not damaged:  # "Pare-chocs avant : aucun dommage" -> which view was photographed
        view_match = re.search(r"vue\s+(avant|arriere|laterale?|gauche|droite)|(front|rear|side) view", folded)
        zone_text = view_match.group(0) if view_match else text
    return {
        "damaged": damaged, "severity": severity, "damage_area_ratio": round(ratio, 4),
        "zone": zone_text, "sides": sorted(vocab.sides(zone_text)), "parts": sorted(vocab.parts(zone_text)),
        "markers": len(markers), "annotation": text[:200],
    }


# ------------------------------------------------------------------ raster checks
def quality_gate(path: Path) -> str | None:
    """Returns a reason string when the photo is unusable, else None."""
    try:
        from PIL import Image
        import numpy as np
        with Image.open(path) as im:
            im.load()
            w, h = im.size
            gray = np.asarray(im.convert("L").resize((min(w, 512), min(h, 512))), dtype=float)
    except Exception as exc:
        return f"image cannot be decoded ({type(exc).__name__})"
    if min(w, h) < 128:
        return f"resolution too low ({w}x{h})"
    lap = gray[1:-1, 1:-1] * -4 + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    if lap.var() < 12:
        return f"image too blurry or uniform (laplacian variance {lap.var():.1f})"
    return None


@lru_cache(maxsize=1)
def _yolo():
    from ultralytics import YOLO
    return YOLO(str(YOLO_WEIGHTS))


CALIBRATION = YOLO_WEIGHTS.with_name("vehide-calibration.json")


def _inference_settings() -> dict:
    """Detector settings (imgsz, test-time augmentation, score floor) chosen on the dev split and
    stored with the calibration they were measured with, so both always match."""
    try:
        return json.loads(CALIBRATION.read_text(encoding="utf-8")).get("inference", {})
    except (OSError, ValueError):
        return {}


def _calibrated(score: float) -> float:
    """Evidence confidence for a detection = precision measured on VehiDE val for that score bin
    (eval/vehide.py calibrate). Falls back to the raw score."""
    try:
        for b in json.loads(CALIBRATION.read_text(encoding="utf-8"))["bins"]:
            if b["lo"] <= score <= b["hi"] and b["precision"] is not None:
                return float(b["precision"])
    except (OSError, ValueError, KeyError):
        pass
    return round(score, 3)


def analyse_yolo(path: Path, conf: float | None = None) -> dict:
    from PIL import Image
    model = _yolo()
    cfg = _inference_settings()
    pred = model.predict(str(path), conf=conf if conf is not None else cfg.get("conf", 0.25),
                         imgsz=cfg.get("imgsz", 640), augment=cfg.get("augment", False), verbose=False)[0]
    w, h = Image.open(path).size
    dets = []
    for box, nbox, c, p in zip(pred.boxes.xyxy.tolist(), pred.boxes.xyxyn.tolist(), pred.boxes.cls.tolist(),
                               pred.boxes.conf.tolist()):
        name = model.names[int(c)]
        dets.append({"type": VEHIDE_CLASSES.get(name, name), "conf": round(float(p), 3),
                     "area_ratio": round(_area(box) / (w * h), 4),
                     "box": [round(v, 4) for v in nbox]})  # normalised x1, y1, x2, y2 (for display)
    total = sum(d["area_ratio"] for d in dets)
    severe_types = {"missing_part", "tear", "broken_glass", "puncture"}
    if not dets:
        severity = "none"
    elif total > 0.25 or any(d["type"] in severe_types and d["area_ratio"] > 0.08 for d in dets):
        severity = "severe"
    elif total > 0.05 or any(d["type"] in severe_types for d in dets):
        severity = "moderate"
    else:
        severity = "minor"
    return {"damaged": bool(dets), "severity": severity, "detections": dets[:20],
            "damage_types": sorted({d["type"] for d in dets}),
            "max_conf": max((d["conf"] for d in dets), default=0.0), "zone": "", "sides": [], "parts": []}


class VLMAnswer(BaseModel):
    damaged: bool
    severity: Literal["none", "minor", "moderate", "severe"]
    zone: str
    damage_types: list[str]


def analyse_vlm(path: Path, stats: llm.LLMStats) -> dict | None:
    ans = llm.chat_json(
        "You inspect a car photo for an insurance claim. Report only what is visible. "
        "zone: which side/part is damaged (e.g. 'front left door'), or '' if none.",
        VLMAnswer, model=llm.VISION_MODEL, images=[path], stats=stats)
    if ans is None:
        return None
    d = ans.model_dump()
    d.update(sides=sorted(vocab.sides(ans.zone)), parts=sorted(vocab.parts(ans.zone)))
    return d


# ------------------------------------------------------------------------ agent
def run(claim: ClaimFile, use_vlm: bool = False) -> AgentResult:
    res = AgentResult(agent="image")
    stats = llm.LLMStats()
    for att in [a for a in claim.attachments if a.kind == "image"]:
        _one(att, res, use_vlm, stats)
    res.calls, res.regenerations = stats.calls, stats.regenerations
    return res


def _one(att: Attachment, res: AgentResult, use_vlm: bool, stats: llm.LLMStats) -> None:
    eid = f"ev-image-{slug(att.path.stem)}"
    if att.path.suffix.lower() == ".svg":
        try:
            r, backend, conf = analyse_svg(att.path), "svg-vector", 0.88
        except ET.ParseError as exc:
            res.issues.append(AgentIssue(agent="image", state=ErrorState.LOW_QUALITY,
                                         message=f"SVG cannot be parsed: {exc}", source_ref=att.ref))
            return
    else:
        reason = quality_gate(att.path)
        if reason:
            res.issues.append(AgentIssue(agent="image", state=ErrorState.LOW_QUALITY, message=reason,
                                         source_ref=att.ref))
            return
        r, backend, conf = None, None, 0.0
        if YOLO_WEIGHTS.exists():
            r, backend = analyse_yolo(att.path), "yolo-vehide"
            conf = _calibrated(r["max_conf"]) if r["damaged"] else 0.6
        if use_vlm and llm.available(llm.VISION_MODEL):
            v = analyse_vlm(att.path, stats)
            if v is not None:
                if r is None:
                    r, backend, conf = v, "vlm", 0.6
                else:  # merge: VLM gives the zone, YOLO the damage evidence
                    r.update(zone=v["zone"], sides=v["sides"], parts=v["parts"])
                    if v["damaged"] != r["damaged"]:
                        conf = min(conf, 0.5)  # the two models disagree
                    backend += "+vlm"
        if r is None:
            res.issues.append(AgentIssue(agent="image", state=ErrorState.EXTRACTION_FAILED,
                                         message="no vision backend available for raster image", source_ref=att.ref))
            return
    zone = r.get("zone") or "zone non determinee"
    if r["damaged"]:
        txt = f"L'image {att.ref} montre un dommage ({r['severity']}) - zone : {zone}."
    else:
        txt = f"L'image {att.ref} ne montre pas de dommage notable (vue : {zone})."
    res.evidences.append(Evidence(
        evidence_id=f"{eid}-damage", source_type="image", source_ref=att.ref, claim=txt, confidence=conf,
        attributes={"kind": "image_damage", "backend": backend, **r}, produced_by="image"))
