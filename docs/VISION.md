# Vision model: VehiDE damage detector

The image agent analyses real photos with a YOLOv8s detector fine-tuned on **VehiDE**, a public dataset of labelled car-damage photos (Kaggle, Apache 2.0). SVG drawings from the synthetic dataset still go through the vector analyser.

## Data split

| Split | Photos | Use |
|---|---|---|
| train | 11,621 | training |
| val | 1,162 (half of the official val set) | early stopping and confidence calibration |
| test | 1,162 (the other half, one corrupt file skipped) | final evaluation, run once |

The dataset is not committed (`data/vehide/` is git-ignored). To prepare it:

```
python -m eval.vehide prepare --zip <path to the VehiDE zip>
```

## Training

```
python -m eval.vehide train --epochs 30 --imgsz 640 --model yolov8s.pt --batch 16
python -m eval.vehide train --resume       # continue an interrupted run
```

Training took 30 epochs (68 min on an RTX 4060 Laptop GPU, 8 GB). The best weights are copied to `models/vehide-yolo.pt` (git-ignored; set `VERICLAIM_YOLO` to use another file).

## Results on the held-out test half (`python -m eval.vehide evaluate`)

| Metric | Value |
|---|---|
| mAP50 | 0.487 |
| mAP50-95 | 0.308 |
| Box precision / recall | 0.597 / 0.464 |
| Damaged photos flagged as damaged (300 photos) | 87% |
| Latency per photo (p50 / p95) | 32 ms / 45 ms |

mAP50-95 per class: broken glass 0.59, missing part 0.49, broken light 0.32, puncture 0.31, tear 0.18, scratch 0.16, dent 0.11. Thin damage such as scratches and dents is the hardest.

## Confidence calibration (`python -m eval.vehide calibrate`)

The confidence of a photo's damage evidence is not the raw detector score. It is measured on the **val** split only: for each band of the top box score, it is the share of top boxes that overlap a labelled damage (IoU ≥ 0.5).

| Top score | Val photos | Evidence confidence |
|---|---|---|
| 0.25–0.40 | 102 | 0.34 |
| 0.40–0.55 | 159 | 0.55 |
| 0.55–0.70 | 246 | 0.67 |
| 0.70–1.00 | 607 | 0.85 |

These values are for the inference settings in use: 960 px input with test-time augmentation (flipped and rescaled copies), score floor 0.25. The settings were chosen on a real-photo **dev** split built from val photos only (`--split dev --seed 7 --raster-dir data/vehide/yolo/val/images --name dev-photos`):

| Setting | Dev decision + route | Dev automatic precision |
|---|---|---|
| 640 px | 84.2% | 100% |
| 960 px | 85.0% | 100% |
| 640 px + augmentation | 85.0% | 100% |
| **960 px + augmentation** | **89.2%** | **100%** |
| 640 px, score floor 0.15 | 84.2% | 100% |

`python -m eval.vehide calibrate --imgsz 960 --augment` writes the calibration and the settings together.

When a claim has several photos, the clearest one carries the photo evidence: one blurry photo next to clear ones no longer forces a human review.

The arbiter needs a confidence of 0.6 or more to decide automatically, so photos with a top score under 0.55 send the claim to human review. The calibration is stored in `models/vehide-calibration.json`.

## End to end with real photos

The 200 test claims are regenerated with the same seed and the drawings replaced by held-out VehiDE photos:

```
python -m eval.generate --split test --n 200 --seed 4242 --raster-dir data/vehide/yolo/test/images --name test-photos
python -m eval.run_eval --split test-photos
```

| Photos | Decision + route | Automatic precision | Review rate |
|---|---|---|---|
| Synthetic drawings | 89.0% | 98.1% | 47.5% |
| Real VehiDE photos, 640 px (first run) | 71.5% | 97.3% | 63.0% |
| Real VehiDE photos, 960 px + augmentation | 77.5% | 97.7% | 57.0% |

These three rows use the **flag** zone policy (the behaviour before the leakage fix). Under the default **strict**
policy, a claim is paid automatically only if a photo confirms where the damage is. The detector never gives the
side of the car, so on real photos automatic payments become rare:

| Photos, strict zone policy | Decision + route | Automatic precision | Automated | Wrong automatic payouts |
|---|---|---|---|---|
| Synthetic drawings | 80.0% | 100% | 42.5% | 0 (2 under flag) |
| Real VehiDE photos, 960 px + augmentation | 48.0% | 100% | 12.5% | 0 (2 under flag) |

The accuracy loss comes mostly from clean claims sent to human review when the detector is unsure. Automatic decisions stay precise.

## Limits

- The detector does not give the side of the car, so zone contradictions between a photo and the repair quote are only caught with annotated drawings or the optional vision LLM. Under the strict zone policy such claims go to a handler instead of being paid; side-of-car (viewpoint) estimation is the next step.
- VehiDE has no photos without damage, so false positives on undamaged cars are not measured.
