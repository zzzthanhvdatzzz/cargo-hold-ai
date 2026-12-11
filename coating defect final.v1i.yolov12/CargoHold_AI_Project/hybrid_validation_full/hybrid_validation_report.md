# Hybrid 2-Tier Validation Report

- Generated: `2026-11-07T15:55:19+07:00`
- Weights: `CargoHold_AI_Project\best.pt`
- Data: `extra_datasets\_merged_cargo_hold_fine\cargo_hold_unified_seg.yaml`
- Gate: **FAIL**

## Tier 1 — data audit

- Passed: **True**
- Images: 24421
- Instances: 114642
- Issues: {}

## Tier 2 — fine-class mask metrics (Ultralytics)

- Mask mAP50-95: **0.2234**
- Mask mAP50: 0.4481
- Mask mAP75: 0.1858
- Box mAP50-95: 0.2676
- Classes with GT: surface_rust, paint_peeling, paint_flaking, paint_blistering, paint_crack, paint_sagging, paint_orange_peel, paint_scratches, paint_damage, wet_area_water, water_marks, oil_marks, paint_pinholes, paint_solvent_pop, paint_dust_nibs, paint_fisheye
- Classes without GT: —
- Mask mAP50-95 (full contract, absent = 0): 0.2234

| Class | Mask mAP50-95 |
|---|---:|
| surface_rust | 0.1439 |
| paint_peeling | 0.2442 |
| paint_flaking | 0.1349 |
| paint_blistering | 0.1643 |
| paint_crack | 0.1272 |
| paint_sagging | 0.1341 |
| paint_orange_peel | 0.3692 |
| paint_scratches | 0.1355 |
| paint_damage | 0.4168 |
| wet_area_water | 0.5216 |
| water_marks | 0.2823 |
| oil_marks | 0.0740 |
| paint_pinholes | 0.2454 |
| paint_solvent_pop | 0.1212 |
| paint_dust_nibs | 0.1348 |
| paint_fisheye | 0.3243 |

## Tier 1 — family-level instance metrics @ IoU 0.5

- Images: 2326 processed, 2326/2326 selected (sampling: full, seed: 42)
- GT / predicted instances: 11125 / 6762
- Macro-F1: **0.4570**
- Micro precision/recall/F1: {'precision': 0.557232, 'recall': 0.338697, 'f1': 0.421312}
- Matched instances: 3769
- Family accuracy: 0.9997
- Fine accuracy: 0.9928
- Cross-family rate: **0.0003**
- Accuracy and cross-family rate are computed over matched instances only; unmatched GT counts as FN, not as a family error.

| Family | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| contamination | 193 | 37 | 29 | 156 | 0.5606 | 0.1917 | 0.2857 |
| surface_degradation | 10386 | 3376 | 2819 | 7010 | 0.5450 | 0.3251 | 0.4072 |
| moisture | 546 | 355 | 146 | 191 | 0.7086 | 0.6502 | 0.6781 |

## Gate failures

| Code | Message | Value | Threshold |
|---|---|---|---|
| gate.tier2_seg_map_low | Tier 2 mask mAP50-95 thấp hơn ngưỡng. | 0.22335300360591342 | 0.3 |
| gate.tier2_per_class_map_low | Tier 2 mask mAP50-95 của surface_rust thấp hơn ngưỡng. | 0.14392687931523876 | 0.2 |
| gate.tier2_per_class_map_low | Tier 2 mask mAP50-95 của paint_flaking thấp hơn ngưỡng. | 0.13487280657973927 | 0.2 |
| gate.tier2_per_class_map_low | Tier 2 mask mAP50-95 của paint_blistering thấp hơn ngưỡng. | 0.16430688715122824 | 0.2 |
| gate.tier2_per_class_map_low | Tier 2 mask mAP50-95 của paint_crack thấp hơn ngưỡng. | 0.1271616017409408 | 0.2 |
| gate.tier2_per_class_map_low | Tier 2 mask mAP50-95 của paint_sagging thấp hơn ngưỡng. | 0.13413276901667587 | 0.2 |
| gate.tier2_per_class_map_low | Tier 2 mask mAP50-95 của paint_scratches thấp hơn ngưỡng. | 0.13546280606691294 | 0.2 |
| gate.tier2_per_class_map_low | Tier 2 mask mAP50-95 của oil_marks thấp hơn ngưỡng. | 0.07398333342081195 | 0.2 |
| gate.tier2_per_class_map_low | Tier 2 mask mAP50-95 của paint_solvent_pop thấp hơn ngưỡng. | 0.12123850102578611 | 0.2 |
| gate.tier2_per_class_map_low | Tier 2 mask mAP50-95 của paint_dust_nibs thấp hơn ngưỡng. | 0.13482735611487157 | 0.2 |
| gate.tier1_macro_f1_low | Tier 1 family macro-F1 thấp hơn ngưỡng. | 0.457018 | 0.6 |
| gate.tier1_recall_low | Tier 1 recall của contamination thấp hơn ngưỡng. | 0.19171 | 0.7 |
| gate.tier1_recall_low | Tier 1 recall của surface_degradation thấp hơn ngưỡng. | 0.325053 | 0.65 |

## Warnings

Không có warning.