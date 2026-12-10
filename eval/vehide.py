"""VehiDE pipeline: VIA annotations -> YOLO dataset -> fine-tune -> evaluate.

    python -m eval.vehide prepare --zip "%USERPROFILE%\\Downloads\\archive.zip"   # or --src data/vehide
    python -m eval.vehide train --epochs 30 --imgsz 640 --model yolov8s.pt
    python -m eval.vehide evaluate

Outputs: models/vehide-yolo.pt (used by the image agent) and results/vision/metrics.json.
The raw images stay in data/vehide/ (git-ignored), never in the repository.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "vehide"
YOLO_DIR = SRC / "yolo"
MODEL_OUT = ROOT / "models" / "vehide-yolo.pt"
RESULTS = ROOT / "results" / "vision"

CLASSES = ["mat_bo_phan", "rach", "mop_lom", "tray_son", "thung", "be_den", "vo_kinh"]
EN = {"mat_bo_phan": "missing_part", "rach": "tear", "mop_lom": "dent", "tray_son": "scratch",
      "thung": "puncture", "be_den": "broken_light", "vo_kinh": "broken_glass"}


def _find_annos(src: Path) -> dict[str, Path]:
    found = {}
    for p in src.rglob("*.json"):
        n = p.name.lower()
        if "via" in n or "anno" in n:
            found["val" if "val" in n else "train"] = p
    return found


def _index_images(src: Path) -> dict[str, Path]:
    idx = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        for p in src.rglob(ext):
            if "yolo" not in p.parts:
                idx.setdefault(p.name, p)
    return idx


def _records(anno: dict):
    items = anno.values() if isinstance(anno, dict) else anno
    for it in items:
        if not isinstance(it, dict) or not (it.get("filename") or it.get("name")):
            continue
        regions = it.get("regions") or []
        if isinstance(regions, dict):
            regions = list(regions.values())
        yield it.get("filename") or it["name"], regions


def prepare(src: Path, zip_path: Path | None, val_test_split: float = 0.5, seed: int = 42) -> dict:
    if zip_path:
        print(f"extracting {zip_path} -> {src}")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(src)
    annos = _find_annos(src)
    if "train" not in annos:
        raise SystemExit(f"no VIA annotation json found under {src}")
    images = _index_images(src)
    from PIL import Image
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    stats = Counter()
    # official val is split in two halves: 'val' (early stopping) and 'test' (reported, never seen in training)
    splits = {"train": list(_records(json.loads(annos["train"].read_text(encoding="utf-8"))))}
    val = list(_records(json.loads(annos["val"].read_text(encoding="utf-8")))) if "val" in annos else []
    random.Random(seed).shuffle(val)
    k = int(len(val) * val_test_split)
    splits["val"], splits["test"] = val[:k], val[k:]
    for split, recs in splits.items():
        (YOLO_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / split / "labels").mkdir(parents=True, exist_ok=True)
        for fname, regions in recs:
            img = images.get(Path(fname).name)
            if img is None:
                stats["missing_image"] += 1
                continue
            try:
                w, h = Image.open(img).size
            except Exception:
                stats["bad_image"] += 1
                continue
            lines = []
            for r in regions:
                sa, ra = r.get("shape_attributes", r), r.get("region_attributes", r)
                cls = ra.get("class") or ra.get("name") or next(iter(ra.values()), None)
                if cls not in CLASSES:
                    stats[f"unknown_class:{cls}"] += 1
                    continue
                xs = sa.get("all_points_x") or sa.get("all_x")
                ys = sa.get("all_points_y") or sa.get("all_y")
                if not xs and "x" in sa:
                    xs = [sa["x"], sa["x"] + sa["width"]]
                    ys = [sa["y"], sa["y"] + sa["height"]]
                if not xs:
                    continue
                x0, x1 = max(0, min(xs)), min(w, max(xs))
                y0, y1 = max(0, min(ys)), min(h, max(ys))
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                lines.append(f"{CLASSES.index(cls)} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} "
                             f"{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
                stats[f"{split}:{cls}"] += 1
            dst = YOLO_DIR / split / "images" / img.name
            if not dst.exists():
                try:
                    dst.hardlink_to(img)
                except OSError:
                    shutil.copy2(img, dst)
            (YOLO_DIR / split / "labels" / (img.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
            stats[f"{split}:images"] += 1
    (YOLO_DIR / "data.yaml").write_text(
        f"path: {YOLO_DIR.as_posix()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    return dict(stats)


def train(epochs: int, imgsz: int, model: str, batch: int, resume: bool = False) -> Path:
    from ultralytics import YOLO
    t0 = time.time()
    last = ROOT / "runs" / "vehide" / "weights" / "last.pt"
    if resume and last.exists():  # continue an interrupted run (same args, optimizer state, epoch)
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(model).train(data=str(YOLO_DIR / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=batch, device=0, workers=4,
                          project=str(ROOT / "runs"), name="vehide", exist_ok=True, patience=10, seed=0,
                          verbose=False)
    best = ROOT / "runs" / "vehide" / "weights" / "best.pt"
    MODEL_OUT.parent.mkdir(exist_ok=True)
    shutil.copy2(best, MODEL_OUT)
    (ROOT / "runs" / "vehide" / "train_seconds.txt").write_text(f"{time.time() - t0:.0f}")
    print(MODEL_OUT)
    return MODEL_OUT


def evaluate(imgsz: int = 640) -> dict:
    """Held-out half of the official VehiDE val set (never used for training or early stopping)."""
    from ultralytics import YOLO
    m = YOLO(str(MODEL_OUT))
    r = m.val(data=str(YOLO_DIR / "data.yaml"), split="test", imgsz=imgsz, device=0, verbose=False,
              project=str(ROOT / "runs"), name="vehide-test", exist_ok=True)
    per_class = {EN[CLASSES[i]]: round(float(r.box.maps[i]), 3) for i in range(len(CLASSES))}
    # image-level: "does the agent see damage" + latency of the agent backend
    imgs = sorted((YOLO_DIR / "test" / "images").glob("*"))[:300]
    from vericlaim.agents.image import analyse_yolo
    hit, lat = 0, []
    for p in imgs:
        t = time.perf_counter()
        out = analyse_yolo(p)
        lat.append(time.perf_counter() - t)
        hit += out["damaged"]
    lat.sort()
    tr = ROOT / "runs" / "vehide" / "train_seconds.txt"
    metrics = {
        "dataset": "VehiDE (Kaggle, Apache 2.0) - test = held-out half of official val",
        "model": "YOLOv8 fine-tuned (detection, 7 damage classes)",
        "test_images": len(list((YOLO_DIR / "test" / "images").glob("*"))),
        "mAP50": round(float(r.box.map50), 3), "mAP50-95": round(float(r.box.map), 3),
        "precision": round(float(r.box.mp), 3), "recall": round(float(r.box.mr), 3),
        "image_level_damage_recall": round(hit / max(1, len(imgs)), 3),
        "latency_ms_per_photo_p50": round(lat[len(lat) // 2] * 1000, 1) if lat else None,
        "latency_ms_per_photo_p95": round(lat[int(len(lat) * 0.95)] * 1000, 1) if lat else None,
        "train_minutes": round(int(tr.read_text()) / 60, 1) if tr.exists() else None,
        "per_class_mAP50-95": per_class,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(json.dumps(metrics, indent=1))
    return metrics


CALIB_OUT = ROOT / "models" / "vehide-calibration.json"
BINS = [0.0, 0.25, 0.4, 0.55, 0.7, 1.01]


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def calibrate(imgsz: int = 640, augment: bool = False, conf: float = 0.25) -> dict:
    """Map the detector's top box score to an evidence confidence, measured on the VAL split only.

    For each val photo the top-scoring box counts as correct when it overlaps a labelled damage
    (IoU >= 0.5, any class). Confidence for a score bin = share of correct top boxes in that bin.
    """
    from ultralytics import YOLO
    m = YOLO(str(MODEL_OUT))
    stats = [[0, 0] for _ in BINS[:-1]]
    for img in sorted((YOLO_DIR / "val" / "images").glob("*")):
        lab = YOLO_DIR / "val" / "labels" / (img.stem + ".txt")
        if not lab.exists():
            continue
        try:
            pred = m.predict(str(img), conf=conf, imgsz=imgsz, augment=augment, verbose=False, device=0)[0]
        except Exception:
            continue
        if not len(pred.boxes):
            continue
        k = int(pred.boxes.conf.argmax())
        score, box = float(pred.boxes.conf[k]), pred.boxes.xyxyn[k].tolist()
        gts = []
        for line in lab.read_text().splitlines():
            if line.strip():
                _, cx, cy, w, h = map(float, line.split()[:5])
                gts.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        ok = any(_iou(box, g) >= 0.5 for g in gts)
        for i in range(len(BINS) - 1):
            if BINS[i] <= score < BINS[i + 1]:
                stats[i][0] += ok; stats[i][1] += 1
    bins = [{"lo": BINS[i], "hi": min(1.0, BINS[i + 1]), "n": n,
             "precision": round(c / n, 3) if n else None} for i, (c, n) in enumerate(stats)]
    bins = [b for b in bins if b["n"]]
    out = {"split": "val", "rule": "top box IoU>=0.5 with any labelled damage",
           "inference": {"imgsz": imgsz, "augment": augment, "conf": conf}, "bins": bins}
    CALIB_OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--src", type=Path, default=SRC)
    pp.add_argument("--zip", type=Path)
    tp = sub.add_parser("train")
    tp.add_argument("--epochs", type=int, default=30)
    tp.add_argument("--imgsz", type=int, default=640)
    tp.add_argument("--model", default="yolov8s.pt")
    tp.add_argument("--batch", type=int, default=16)
    tp.add_argument("--resume", action="store_true")
    ep = sub.add_parser("evaluate")
    ep.add_argument("--imgsz", type=int, default=640)
    cp = sub.add_parser("calibrate")
    cp.add_argument("--imgsz", type=int, default=640)
    cp.add_argument("--augment", action="store_true")
    cp.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.src, a.zip)
    elif a.cmd == "train":
        train(a.epochs, a.imgsz, a.model, a.batch, a.resume)
    elif a.cmd == "calibrate":
        calibrate(a.imgsz, a.augment, a.conf)
    else:
        evaluate(a.imgsz)
