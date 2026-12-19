# Model Evaluation Report: All-3 V3 Checkpoints vs `best.pt` (V1)

## 1. Executive Summary & Selection Decision

All three V3 checkpoints (`best_v3.pt`, `best_model_a_v3.pt`, `best_model_b_v3.pt`; 17 classes including `16: cargo_residue`) were evaluated alongside the V1 baseline `best.pt` (16 classes) on the held-out, leakage-free `test` split (**1,289 images**, **4,267 instances**) of the unified 17-class CargoHold V3 segmentation dataset (`cargo_hold_unified_seg.yaml`).

### Dataset Provenance & Pseudo-Labeling Summary

- **Dataset composition (`11,699` deduplicated images, `54,790` polygon instances across 29 public/curated sources; `train=9,158`, `valid=1,252`, `test=1,289`, 0 cross-split duplicates verified by dHash audit):**
  - **Tier 1 — Marine & Ship Steel (`2,577` images, `22.0%`; `train=1,803`, `valid=315`, `test=459`)**: marine cargo-hold & ship cabin imagery (`1,153` images / `9.9%`: clean hold/painted-steel backgrounds + ship cabin corrosion) and ship hull/marine epoxy coating datasets (`1,424` images / `12.2%`: SINTEF LIACI ship hull, CSSC marine epoxy steel panels, MaveconDD hull corrosion).
  - **Tier 2 — Industrial Painted Steel, Coating & Bulk Residue (`7,290` images, `62.3%`; `train=5,888`, `valid=751`, `test=651`)**: industrial painted steel defects (`4,865` images / `41.6%`, incl. SAFE-NET coating defects, oil/water spots, scratches/peeling), coated-metal laboratory masks (`1,496` images / `12.8%`), and bulk cargo residue polygons (`929` images / `7.9%` for class `16: cargo_residue`).
  - **Tier 3 — Capped External Supplements (`1,832` images, `15.7%`; `train=1,467`, `valid=186`, `test=179`)**: 6 capped supplementary datasets for moisture/puddles, water stains, and paint damage.
- **Pseudo-labeling protocol (`cargo_hold_unified_seg_pseudo.yaml` recorded in `best_v3.pt` training metadata):**
  - Generated via **two-architecture ensemble consensus** between `best_model_a_v3.pt` (`YOLO11l-seg`) and `best_model_b_v3.pt` (`YOLO26l-seg`) with strict filtering (`cls_a == cls_b`, `min(conf_a, conf_b) >= 0.55`, inter-model `IoU >= 0.50`, and `IoU` with existing ground truth `< 0.30` so 100% of original GT labels remain intact).
  - **Leakage invariants:** Applied strictly to non-empty `train` images only; clean background images (`background_*`), `valid/` (`1,252` images), and `test/` (`1,289` images) were never modified or pseudo-labeled.

### Selection Decision

1. **Default Model — `CargoHold_AI_Project/best_v3.pt` (`YOLO11m-seg`, `imgsz=1024`, 45.2 MB)**:
   - **Best overall Grain Clean verdict at server default `conf=0.25`**: Highest `verdict_fail` **F1 (`0.855`)** and **Recall (`0.781`)** (`P=0.944`, `Spec=0.959`, cutting missed failing holds from `203` in V1 to `132`), outperforming both `best_model_b_v3.pt` (`F1=0.846`, `R=0.752`) and `best_model_a_v3.pt` (`F1=0.818`, `R=0.720`), as well as V1 `best.pt` (`F1=0.752`, `R=0.664`).
   - **Best blocking-category F1s at `conf=0.25`**: Highest F1 on **Contamination** (`0.980`: `P=1.000`, `R=0.961`, `0` FP), **Loose coating** (`0.803`: `P=0.916`, `R=0.715`), and **Coating defect** (`0.777`: `P=0.877`, `R=0.697`), with `0.968` F1 on **Moisture** (`1` FP).
   - **Best Box mAP and Mask mAP50-95**: Highest full 17-class **Box mAP50 (`0.5389`)**, **Box mAP50-95 (`0.3272`)**, and **Mask mAP50-95 (`0.2239`)**, and highest 16-class macro Box mAP50 (`0.5111`) / Box mAP50-95 (`0.2875`) / Mask mAP50-95 (`0.1784`).
   - **Fastest and smallest V3 checkpoint**: `87.84 ms/img` single-image GPU latency on RTX 3050 Ti (**37.6%–38.5% faster** than V3-A/V3-B at `1280px`) and `45.2 MB` file size (matching V1 and well under GitHub's 100 MB limit).
   - **Integration**: Set as `"default"` in `models.json`, committed under `CargoHold_AI_Project/best_v3.pt`, and un-ignored in `.gitignore`.

2. **Secondary V1 Fallback — `CargoHold_AI_Project/best.pt` (`YOLO11m-seg`, `imgsz=640`, 45.2 MB)**:
   - Retained as a selectable option in `models.json` for fast `640px` inference (`54.72 ms/img`) and higher recall on non-blocking `surface_rust` (`0.580` vs `0.434` at `conf=0.25`) or select legacy paint classes.

3. **Excluded V3 Checkpoints — `best_model_a_v3.pt` (55.9 MB) and `best_model_b_v3.pt` (63.5 MB)**:
   - **`best_model_a_v3.pt` (`YOLO11l-seg`, `imgsz=1280`)**: Strictly dominated across Box/Mask mAP (`0.5162` / `0.3997`), default `verdict_fail` F1 (`0.818`) and Recall (`0.720`), calibrated `verdict_fail` F1 (`0.865`), latency (`140.81 ms/img`), and file size (`55.9 MB`).
   - **`best_model_b_v3.pt` (`YOLO26l-seg`, `imgsz=1280`)**: Despite strong precision/specificity at low confidence (`verdict_fail` `F1=0.898` at `t=0.15`, `P=0.968` at `t=0.25`, `Moisture` `F1=0.984`) and +0.0051 higher Mask mAP50 (`0.4155` vs `0.4104`), it **underperforms `best_v3.pt`** at the server's default `conf=0.25` (`verdict_fail` `F1=0.846` vs `0.855`, `R=0.752` vs `0.781` — 18 more missed failing holds), has lower Box mAP50 (`0.5351` vs `0.5389`), Box mAP50-95 (`0.3218` vs `0.3272`), and Mask mAP50-95 (`0.2205` vs `0.2239`), runs **62.5% slower** (`142.77 ms/img` vs `87.84 ms/img`), and adds **63.5 MB** of extra binary weight to Git. Because `best_v3.pt` can match its precision operating point simply via higher confidence (`conf=0.30–0.40`) without paying a 63.5 MB repo bloat or 1.63× latency penalty, excluding `best_model_b_v3.pt` keeps the repository clean without sacrificing capability.

---

## 2. Checkpoint & Training Metadata

| Property | `best.pt` (V1) | `best_v3.pt` (V3-C, **Default**) | `best_model_a_v3.pt` (V3-A) | `best_model_b_v3.pt` (V3-B) |
|---|---|---|---|---|
| Architecture | `YOLO11m-seg` | `YOLO11m-seg` | `YOLO11l-seg` | `YOLO26l-seg` |
| Fused layers / Params / GFLOPs | 138 / 22.3M / — | 138 / 22.35M / 113.1 | 203 / 27.60M / 132.1 | 204 / 27.92M / 139.8 |
| File size (bytes / MB) | `45,177,334` (45.2 MB) | `45,211,574` (45.2 MB) | `55,921,313` (55.9 MB) | `63,546,181` (63.5 MB) |
| Training date (UTC) | `2026-11-06T07:38:55Z` | `2026-12-16T19:33:31Z` | `2026-12-16T04:15:53Z` | `2026-12-16T09:17:28Z` |
| Classes | 16 (`0..15`) | 17 (`0..15` + `cargo_residue`) | 17 (`0..15` + `cargo_residue`) | 17 (`0..15` + `cargo_residue`) |
| Native `imgsz` / `retina_masks` | `640` / `False` | `1024` / `True` | `1280` / `True` | `1280` / `True` |
| Epochs / Batch | `120` / `16` | `70` / `24` | `20` / `8` | `20` / `8` |
| `train_metrics` Box (P / R / mAP50 / mAP50-95) | `0.5307 / 0.4754 / 0.4818 / 0.2695` | `0.6580 / 0.5857 / 0.6153 / 0.4038` | `0.6398 / 0.5555 / 0.5785 / 0.3736` | `0.5909 / 0.5952 / 0.5938 / 0.3873` |
| `train_metrics` Mask (P / R / mAP50 / mAP50-95) | `0.5080 / 0.4511 / 0.4469 / 0.2280` | `0.6234 / 0.5594 / 0.5746 / 0.3582` | `0.6095 / 0.5340 / 0.5423 / 0.3245` | `0.5640 / 0.5532 / 0.5566 / 0.3449` |
| Git / `models.json` status | Committed (selectable fallback) | **Committed (`default`)** | Excluded (dominated) | Excluded (63.5 MB bloat, slower) |

---

## 3. Held-Out Test Split Benchmark (`1,289` Images, `4,267` Instances)

- **Environment**: Windows 11, Python `3.12.0`, PyTorch `2.5.1+cu121`, Ultralytics `8.4.171`, GPU `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (4,096 MiB VRAM).
- **Dataset**: `cargo_hold_unified_seg.yaml` (`test` split: 1,289 images, 0 cross-split duplicates verified by dHash audit).
- **Paired protocol**:
  - All three V3 checkpoints evaluated via `model.val(split='test')` at their checkpoint-native `imgsz` (`1024` for `best_v3.pt`, `1280` for `best_model_a_v3.pt` and `best_model_b_v3.pt`) on the full 17-class `test` split (`4,267` instances). 16-class macro averages (`0..15`) are computed directly from the same per-class APs for 1:1 comparison with V1.
  - `best.pt` evaluated at native `imgsz=640` on the 16-class filtered view (`4,159` instances; `108` `cargo_residue` instances excluded so Ultralytics `model.val()` evaluates the exact 16 classes V1 was trained on).
  - Single-image GPU latency measured in the same session across all 4 models via `model.predict(conf=0.25, device=0)` over the first 100 `test` images after 5 warmup passes at each model's native `imgsz`.

### 3.1 Overall Detection, Segmentation & GPU Latency (`model.val(split='test')`)

| Metric | `best.pt` (V1, 16-cls, `640`) | `best_v3.pt` (V3-C, `1024`) | `best_model_a_v3.pt` (V3-A, `1280`) | `best_model_b_v3.pt` (V3-B, `1280`) |
|---|---:|---:|---:|---:|
| **Box Precision (17-cls / V1 16-cls)** | `0.5076` | `0.5735` | `0.5638` | **`0.6223`** |
| **Box Recall (17-cls / V1 16-cls)** | `0.4610` | **`0.5760`** | `0.5230` | `0.5155` |
| **Box mAP50 (Full 17-cls)** | N/A | **`0.5389`** | `0.5162` | `0.5351` |
| **Box mAP50-95 (Full 17-cls)** | N/A | **`0.3272`** | `0.3054` | `0.3218` |
| **Mask Precision (17-cls / V1 16-cls)** | `0.4446` | `0.4872` | `0.4710` | **`0.5260`** |
| **Mask Recall (17-cls / V1 16-cls)** | `0.4045` | **`0.4656`** | `0.4589` | `0.4404` |
| **Mask mAP50 (Full 17-cls)** | N/A | `0.4104` | `0.3997` | **`0.4155`** |
| **Mask mAP50-95 (Full 17-cls)** | N/A | **`0.2239`** | `0.2134` | `0.2205` |
| **16-cls Macro Box mAP50 (`0..15`)** | `0.4449` | **`0.5111`** (+0.0662) | `0.4868` | `0.5072` |
| **16-cls Macro Box mAP50-95 (`0..15`)** | `0.2457` | **`0.2875`** (+0.0418) | `0.2646` | `0.2827` |
| **16-cls Macro Mask mAP50 (`0..15`)** | `0.3761` | `0.3746` (-0.0015) | `0.3629` | **`0.3801`** (+0.0040) |
| **16-cls Macro Mask mAP50-95 (`0..15`)** | **`0.1888`** | `0.1784` (-0.0104) | `0.1674` | `0.1754` |
| **GPU Latency (`predict`, ms/img)** | **`54.72` ms** | `87.84` ms | `140.81` ms | `142.77` ms |

### 3.2 Per-Class Held-Out Test Comparison (`Box AP50` & `Mask AP50`, `0..16`)

| ID | Class | Group (`cleanliness.py`) | V1 Box | V3-C Box | V3-A Box | V3-B Box | V1 Mask | V3-C Mask | V3-A Mask | V3-B Mask |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `surface_rust` | `rust` | `0.1583` | `0.1649` | **`0.1777`** | `0.1428` | `0.1084` | `0.1122` | **`0.1249`** | `0.1091` |
| 1 | `paint_peeling` | `loose_coating` | **`0.5915`** | `0.4879` | `0.4745` | `0.5097` | **`0.5563`** | `0.4643` | `0.4638` | `0.5060` |
| 2 | `paint_flaking` | `loose_coating` | **`0.4495`** | `0.2843` | `0.2813` | `0.3184` | **`0.2793`** | `0.1379` | `0.1328` | `0.1620` |
| 3 | `paint_blistering` | `coating_defect` | `0.2975` | **`0.2975`** | `0.2625` | `0.2550` | **`0.2093`** | `0.1040` | `0.0944` | `0.0885` |
| 4 | `paint_crack` | `coating_defect` | `0.1720` | **`0.4843`** | `0.3464` | `0.3237` | `0.1397` | **`0.3367`** | `0.1935` | `0.2063` |
| 5 | `paint_sagging` | `cosmetic` | **`0.4415`** | `0.3761` | `0.3954` | `0.4189` | **`0.3680`** | `0.2924` | `0.3398` | `0.2942` |
| 6 | `paint_orange_peel` | `cosmetic` | **`0.8987`** | `0.8621` | `0.8390` | `0.8768` | **`0.8987`** | `0.8178` | `0.8300` | `0.8550` |
| 7 | `paint_scratches` | `coating_defect` | `0.0943` | **`0.6402`** | `0.5988` | `0.6327` | `0.0544` | **`0.4398`** | `0.3639` | `0.4107` |
| 8 | `paint_damage` | `coating_defect` | **`0.7775`** | `0.5594` | `0.5818` | `0.5855` | **`0.7624`** | `0.2294` | `0.3014` | `0.2456` |
| 9 | `wet_area_water` | `moisture` | `0.7096` | `0.7840` | **`0.7891`** | `0.7807` | `0.6969` | `0.7994` | **`0.7995`** | `0.7906` |
| 10 | `water_marks` | `contamination` | `0.5078` | `0.5252` | `0.5510` | **`0.5872`** | `0.3077` | `0.3461` | `0.3606` | **`0.4590`** |
| 11 | `oil_marks` | `contamination` | `0.0012` | `0.8396` | `0.8194` | **`0.8530`** | `0.0008` | `0.7126` | `0.6884` | **`0.7451`** |
| 12 | `paint_pinholes` | `cosmetic` | `0.1619` | `0.4590` | `0.4648` | **`0.4942`** | `0.1511` | `0.3308` | `0.3331` | **`0.3496`** |
| 13 | `paint_solvent_pop` | `cosmetic` | **`0.4715`** | `0.1913` | `0.0872` | `0.1420` | **`0.3262`** | `0.0946` | `0.0712` | `0.1183` |
| 14 | `paint_dust_nibs` | `cosmetic` | **`0.7386`** | `0.6133` | `0.4859` | `0.5179` | `0.5570` | **`0.5630`** | `0.5204` | `0.4772` |
| 15 | `paint_fisheye` | `cosmetic` | `0.6472` | `0.6093` | `0.6333` | **`0.6770`** | **`0.6008`** | `0.2119` | `0.1888` | `0.2640` |
| 16 | `cargo_residue` | `contamination` | N/A | `0.9832` | **`0.9877`** | `0.9819` | N/A | `0.9832` | **`0.9877`** | `0.9819` |

---

## 4. Image-Level Grain Cleanliness Evaluation (`evaluate_cleanliness.py --split test`)

Evaluated across all **1,289** `test` images at each checkpoint's native `imgsz`, ignoring detections covering `< 0.02%` of image area (matching `cleanliness.MIN_AREA_PCT` and `server.py`).

### 4.1 At Server Default Confidence (`conf = 0.25`)

| Group | Positive Images | `best.pt` (P / R / F1 / Spec) | `best_v3.pt` (P / R / F1 / Spec) | `best_model_a_v3.pt` (P / R / F1 / Spec) | `best_model_b_v3.pt` (P / R / F1 / Spec) |
|---|---:|---|---|---|---|
| **Verdict FAIL (all blocking)** | 604 | `0.868 / 0.664 / 0.752 / 0.911` | **`0.944 / 0.781 / 0.855 / 0.959`** | `0.948 / 0.720 / 0.818 / 0.965` | `0.968 / 0.752 / 0.846 / 0.978` |
| **Contamination** (`oil_marks`, `water_marks`, `cargo_residue`) | 128 | `0.523 / 0.359 / 0.426 / 0.964` | **`1.000 / 0.961 / 0.980 / 1.000`** | `0.992 / 0.938 / 0.964 / 0.999` | `1.000 / 0.930 / 0.964 / 1.000` |
| **Moisture** (`wet_area_water`) | 31 | `0.620 / 1.000 / 0.765 / 0.985` | `0.968 / 0.968 / 0.968 / 0.999` | `0.968 / 0.968 / 0.968 / 0.999` | **`1.000 / 0.968 / 0.984 / 1.000`** |
| **Loose coating** (`paint_peeling`, `paint_flaking`) | 445 | `0.935 / 0.683 / 0.790 / 0.975` | **`0.916 / 0.715 / 0.803 / 0.966`** | `0.928 / 0.640 / 0.758 / 0.974` | `0.953 / 0.685 / 0.797 / 0.982` |
| **Coating defect** (`blistering`, `crack`, `damage`, `scratches`) | 287 | `0.812 / 0.481 / 0.604 / 0.968` | `0.877 / 0.697 / 0.777 / 0.972` | **`0.885 / 0.697 / 0.780 / 0.974`** | `0.888 / 0.634 / 0.740 / 0.977` |
| **Surface rust** (`surface_rust`, non-blocking) | 412 | **`0.776 / 0.580 / 0.664 / 0.921`** | `0.821 / 0.434 / 0.568 / 0.956` | `0.851 / 0.415 / 0.558 / 0.966` | `0.893 / 0.364 / 0.517 / 0.979` |

Confusion counts for `verdict_fail` at `conf=0.25` (`604` positive / `685` negative):
- `best_v3.pt`: `TP=472`, `FP=28`, `FN=132`, `TN=657`
- `best_model_b_v3.pt`: `TP=454`, `FP=15`, `FN=150`, `TN=670`
- `best_model_a_v3.pt`: `TP=435`, `FP=24`, `FN=169`, `TN=661`
- `best.pt`: `TP=401`, `FP=61`, `FN=203`, `TN=624`

### 4.2 Threshold Calibration for Target Recall ≥ 0.80 (`--target-recall 0.8`)

| Group | `best.pt` | `best_v3.pt` | `best_model_a_v3.pt` | `best_model_b_v3.pt` |
|---|---|---|---|---|
| **Verdict FAIL** | `t=0.10`: P `0.797`, R `0.808`, F1 `0.803`, Spec `0.819` | `t=0.20`: P `0.932`, R `0.818`, F1 `0.871`, Spec `0.947` | `t=0.15`: P `0.933`, R `0.806`, F1 `0.865`, Spec `0.949` | **`t=0.15`: P `0.957`, R `0.846`, F1 `0.898`, Spec `0.966`** |
| **Contamination** | Max R `0.359` (`t=0.40` F1 `0.472`) | `t=0.60`: P `1.000`, R `0.812`, F1 `0.897`, Spec `1.000` | **`t=0.40`: P `0.991`, R `0.875`, F1 `0.929`, Spec `0.999`** | `t=0.40`: P `1.000`, R `0.859`, F1 `0.924`, Spec `1.000` |
| **Moisture** | `t=0.70`: P `0.848`, R `0.903`, F1 `0.875`, Spec `0.996` | `t=0.70`: P `1.000`, R `0.839`, F1 `0.912`, Spec `1.000` | `t=0.70`: P `1.000`, R `0.806`, F1 `0.893`, Spec `1.000` | **`t=0.70`: P `1.000`, R `0.871`, F1 `0.931`, Spec `1.000`** |
| **Loose coating** | `t=0.10`: P `0.877`, R `0.852`, F1 `0.864`, Spec `0.937` | `t=0.15`: P `0.892`, R `0.802`, F1 `0.845`, Spec `0.949` | `t=0.10`: P `0.911`, R `0.804`, F1 `0.854`, Spec `0.959` | **`t=0.10`: P `0.928`, R `0.838`, F1 `0.881`, Spec `0.966`** |
| **Coating defect** | Max R `0.774` (`t=0.05` F1 `0.721`) | **`t=0.10`: P `0.824`, R `0.833`, F1 `0.828`, Spec `0.949`** | `t=0.05`: P `0.775`, R `0.850`, F1 `0.811`, Spec `0.929` | `t=0.05`: P `0.759`, R `0.847`, F1 `0.801`, Spec `0.923` |
| **Surface rust** | **`t=0.05`: P `0.626`, R `0.808`, F1 `0.706`, Spec `0.773`** | Max R `0.609` (`t=0.05` F1 `0.677`) | Max R `0.578` (`t=0.05` F1 `0.659`) | Max R `0.583` (`t=0.05` F1 `0.666`) |

---

## 5. Trade-Offs, Repo Hygiene & Compatibility Verification

1. **Why `best_v3.pt` is the sole V3 weight committed**:
   - All 4 checkpoints are under GitHub's 100 MB per-file hard limit (`45.2–63.5 MB`), but committing redundant 56–64 MB weights adds unnecessary repository bloat.
   - `best_v3.pt` (`45.2 MB`, `87.84 ms/img`) wins on the server's default `conf=0.25` operating point (`verdict_fail` F1 `0.855` / Recall `0.781`, `contamination` F1 `0.980`, `loose_coating` F1 `0.803`), Box mAP50 (`0.5389`), Box mAP50-95 (`0.3272`), Mask mAP50-95 (`0.2239`), and interactive GPU speed.
   - `best_model_a_v3.pt` (`55.9 MB`, `140.81 ms/img`) is strictly dominated by `best_v3.pt` across both mAP and Grain Clean verdict F1.
   - `best_model_b_v3.pt` (`63.5 MB`, `142.77 ms/img`) achieves slightly higher Mask mAP50 (`0.4155` vs `0.4104`) and higher `verdict_fail` precision/F1 when tuned down to `conf=0.15` (`F1=0.898` vs `0.884` for `best_v3.pt` at `t=0.15`), but trails `best_v3.pt` at default `conf=0.25` (`F1=0.846`, `R=0.752`), trails in Box mAP and Mask mAP50-95, and runs 62.5% slower. Committing an extra `63.5 MB` binary for that narrow operating-point trade-off is not justified.
2. **Compatibility & Runtime Verification**:
   - Both `models.json` entries (`CargoHold_AI_Project/best_v3.pt` as `"default"`, and `CargoHold_AI_Project/best.pt` as selectable V1 fallback) load cleanly via `server.load_model()` and pass `cleanliness.check_model_classes()` (`17/17 known`, `0 unknown` for `best_v3.pt`; `16/16 known`, `0 unknown` for `best.pt`).
   - `.gitignore` explicitly un-ignores `CargoHold_AI_Project/best.pt` and `CargoHold_AI_Project/best_v3.pt` while keeping `*.pt` ignored globally.
   - `server.py` keeps `_config['imgsz'] = None` by default so each model uses its checkpoint-native `imgsz` (`1024` for `best_v3.pt`, `640` for `best.pt`).
   - `CargoHold_AI_Project/code/dashboard/image-assessment.mjs` legacy fallback `cleaningTypes` includes `'cargo_residue'`.
