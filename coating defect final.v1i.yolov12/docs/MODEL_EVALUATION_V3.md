# Model Evaluation Report: `best_v3.pt` (V3) vs `best.pt` (V1)

## 1. Executive Summary & Decision

`best_v3.pt` (YOLO11m-seg V3, 17 classes, `imgsz=1024`) is **objectively superior** to the previous default `best.pt` (YOLO11m-seg V1, 16 classes, `imgsz=640`) for the CargoHold AI Grain Cleanliness inspection task on the held-out, leakage-free `test` split (**1,289 images**, **4,267 instances**) of `cargo_hold_unified_seg.yaml`:

- **Grain Clean blocking verdict (`verdict_fail`) at server default `conf=0.25`**:
  - **F1**: `0.855` vs `0.752` (**+0.103**)
  - **Recall**: `0.781` vs `0.664` (**+11.7 pp**, reducing missed failing holds from 203 to 132)
  - **Precision**: `0.944` vs `0.868` (**+7.6 pp**, cutting false alarms from 61 to 28)
  - **Specificity**: `0.959` vs `0.911` (**+4.8 pp**)
- **Grain Clean blocking verdict at target recall ≥ 0.80**:
  - `best_v3.pt` achieves `Recall=0.818`, `Precision=0.932`, `F1=0.871`, `Specificity=0.947` at `conf=0.20` (vs `best.pt` requiring `conf=0.10` for `Recall=0.808`, `Precision=0.797`, `F1=0.803`, `Specificity=0.819`).
- **Critical blocking categories (`conf=0.25`)**:
  - **Contamination** (`oil_marks`, `water_marks`, `cargo_residue`): `F1=0.980` (`P=1.000`, `R=0.961`, `0` FP) vs `F1=0.426` (`P=0.523`, `R=0.359`, `42` FP).
  - **Moisture** (`wet_area_water`): `F1=0.968` (`P=0.968`, `R=0.968`, `1` FP) vs `F1=0.765` (`P=0.620`, `R=1.000`, `19` FP).
  - **Loose coating** (`paint_peeling`, `paint_flaking`): `F1=0.803` vs `F1=0.790`.
- **17th class (`cargo_residue`)**: Natively supported (`Box AP50=0.983`, `Mask AP50=0.983`, `Mask AP50-95=0.952`), matching `cleanliness.py` (`_CLASSES['cargo_residue']`) and `app.js` (`classLabelsVi`).
- **Integration**: `CargoHold_AI_Project/best_v3.pt` is integrated as the default model in `models.json`, while `CargoHold_AI_Project/best.pt` remains selectable in the UI/API (`Model AI`).

---

## 2. Checkpoint & Training Metadata

| Property | `best.pt` (V1) | `best_v3.pt` (V3) |
|---|---|---|
| Architecture | `YOLO11m-seg` (138 fused layers, 22.3M params) | `YOLO11m-seg` (138 fused layers, 22.3M params) |
| File size | `45,177,334` bytes (45.2 MB) | `45,211,574` bytes (45.2 MB) |
| Training date | `2026-11-06T07:38:55Z` | `2026-12-16T19:33:31Z` |
| Classes | 16 (`0..15`) | 17 (`0..15` identical + `16: cargo_residue`) |
| Native `imgsz` | `640` | `1024` (`retina_masks=True`) |
| Epochs / Batch | `120` / `16` | `70` / `24` |
| Checkpoint `train_metrics` Box (P / R / mAP50 / mAP50-95) | `0.5307 / 0.4754 / 0.4818 / 0.2695` | `0.6580 / 0.5857 / 0.6153 / 0.4038` |
| Checkpoint `train_metrics` Mask (P / R / mAP50 / mAP50-95) | `0.5080 / 0.4511 / 0.4469 / 0.2280` | `0.6234 / 0.5594 / 0.5746 / 0.3582` |

---

## 3. Held-Out Test Split Benchmark (`1,289` Images)

- **Environment**: Windows 11, Python `3.12.0`, PyTorch `2.5.1+cu121`, Ultralytics `8.4.171`, GPU `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (4 GB VRAM).
- **Dataset**: `cargo_hold_unified_seg.yaml` (`test` split: 1,289 images, 0 cross-split duplicates verified by dHash audit).
- **Paired protocol**:
  - `best_v3.pt` evaluated at native `imgsz=1024` on the full 17-class `test` split (`4,267` instances). Its 16-class macro average (`0..15`) is also computed directly from the same per-class APs for a 1:1 comparison with V1.
  - `best.pt` evaluated at native `imgsz=640` on a 16-class filtered view (`4,159` instances; `108` `cargo_residue` instances excluded so Ultralytics `model.val()` evaluates the exact 16 classes `best.pt` was trained on).

### 3.1 Overall Detection & Segmentation Metrics (`model.val()`)

| Metric | `best.pt` (16-cls, `imgsz=640`) | `best_v3.pt` (16-cls shared macro, `imgsz=1024`) | `best_v3.pt` (Full 17-cls, `imgsz=1024`) |
|---|---:|---:|---:|
| **Box Precision** | `0.5076` | — | **`0.5738`** |
| **Box Recall** | `0.4610` | — | **`0.5755`** |
| **Box mAP50** | `0.4449` | **`0.5112`** (+0.0663) | **`0.5390`** |
| **Box mAP50-95** | `0.2457` | **`0.2875`** (+0.0418) | **`0.3272`** |
| **Mask Precision** | `0.4446` | — | **`0.4866`** |
| **Mask Recall** | `0.4045` | — | **`0.4657`** |
| **Mask mAP50** | **`0.3761`** | `0.3747` (-0.0014) | **`0.4105`** |
| **Mask mAP50-95** | **`0.1888`** | `0.1784` (-0.0104) | **`0.2239`** |
| **Predict latency (GPU, ms/img)** | `40.96` ms | — | `72.01` ms |

*(Single-image latency measured over 100 test images on RTX 3050 Ti after 5 warmup passes via `model.predict(conf=0.25)`.)*

### 3.2 Per-Class Held-Out Test Comparison (`Box AP50` & `Mask AP50`)

| ID | Class | Group (`cleanliness.py`) | V1 Box AP50 | V3 Box AP50 | V1 Mask AP50 | V3 Mask AP50 |
|---:|---|---|---:|---:|---:|---:|
| 0 | `surface_rust` | `rust` | `0.1583` | **`0.1649`** | `0.1084` | **`0.1119`** |
| 1 | `paint_peeling` | `loose_coating` | **`0.5915`** | `0.4879` | **`0.5563`** | `0.4644` |
| 2 | `paint_flaking` | `loose_coating` | **`0.4495`** | `0.2844` | **`0.2793`** | `0.1380` |
| 3 | `paint_blistering` | `coating_defect` | `0.2975` | **`0.2976`** | **`0.2093`** | `0.1040` |
| 4 | `paint_crack` | `coating_defect` | `0.1720` | **`0.4844`** | `0.1397` | **`0.3385`** |
| 5 | `paint_sagging` | `cosmetic` | **`0.4415`** | `0.3761` | **`0.3680`** | `0.2931` |
| 6 | `paint_orange_peel` | `cosmetic` | **`0.8987`** | `0.8624` | **`0.8987`** | `0.8178` |
| 7 | `paint_scratches` | `coating_defect` | `0.0943` | **`0.6402`** | `0.0544` | **`0.4398`** |
| 8 | `paint_damage` | `coating_defect` | **`0.7775`** | `0.5594` | **`0.7624`** | `0.2292` |
| 9 | `wet_area_water` | `moisture` | `0.7096` | **`0.7841`** | `0.6969` | **`0.7996`** |
| 10 | `water_marks` | `contamination` | `0.5078` | **`0.5252`** | `0.3077` | **`0.3461`** |
| 11 | `oil_marks` | `contamination` | `0.0012` | **`0.8396`** | `0.0008` | **`0.7126`** |
| 12 | `paint_pinholes` | `cosmetic` | `0.1619` | **`0.4590`** | `0.1511` | **`0.3308`** |
| 13 | `paint_solvent_pop` | `cosmetic` | **`0.4715`** | `0.1913` | **`0.3262`** | `0.0946` |
| 14 | `paint_dust_nibs` | `cosmetic` | **`0.7386`** | `0.6133` | `0.5570` | **`0.5629`** |
| 15 | `paint_fisheye` | `cosmetic` | **`0.6472`** | `0.6093` | **`0.6008`** | `0.2119` |
| 16 | `cargo_residue` | `contamination` | N/A | **`0.9832`** | N/A | **`0.9832`** |

---

## 4. Image-Level Grain Cleanliness Evaluation (`evaluate_cleanliness.py --split test`)

Evaluated across all **1,289** `test` images (ignoring detections covering `< 0.02%` of image area, matching `cleanliness.MIN_AREA_PCT`).

### 4.1 At Server Default Confidence (`conf = 0.25`)

| Group | Positive Images | `best.pt` (P / R / F1 / Spec) | `best_v3.pt` (P / R / F1 / Spec) | F1 Delta |
|---|---:|---|---|---:|
| **Verdict FAIL (all blocking groups)** | 604 | `0.868 / 0.664 / 0.752 / 0.911` | **`0.944 / 0.781 / 0.855 / 0.959`** | **+0.103** |
| **Contamination** (`oil_marks`, `water_marks`, `cargo_residue`) | 128 | `0.523 / 0.359 / 0.426 / 0.964` | **`1.000 / 0.961 / 0.980 / 1.000`** | **+0.554** |
| **Moisture** (`wet_area_water`) | 31 | `0.620 / 1.000 / 0.765 / 0.985` | **`0.968 / 0.968 / 0.968 / 0.999`** | **+0.203** |
| **Loose coating** (`paint_peeling`, `paint_flaking`) | 445 | `0.935 / 0.683 / 0.790 / 0.975` | **`0.916 / 0.715 / 0.803 / 0.966`** | **+0.013** |
| **Coating defect** (`paint_blistering`, `crack`, `damage`, `scratches`) | 287 | `0.812 / 0.481 / 0.604 / 0.968` | **`0.877 / 0.697 / 0.777 / 0.972`** | **+0.173** |
| **Surface rust** (`surface_rust`, non-blocking) | 412 | `0.776 / 0.580 / 0.664 / 0.921` | `0.821 / 0.434 / 0.568 / 0.956` | -0.096 |

### 4.2 Threshold Calibration for Target Recall ≥ 0.80

| Group | `best.pt` Best Threshold & Metrics | `best_v3.pt` Best Threshold & Metrics |
|---|---|---|
| **Verdict FAIL** | `t=0.10`: P `0.797`, R `0.808`, F1 `0.803`, Spec `0.819` | **`t=0.20`: P `0.932`, R `0.818`, F1 `0.871`, Spec `0.947`** |
| **Contamination** | Cannot reach R ≥ 0.80 (max F1 `0.472` at `t=0.40`, R `0.359`) | **`t=0.60`: P `1.000`, R `0.812`, F1 `0.897`, Spec `1.000`** |
| **Moisture** | `t=0.70`: P `0.848`, R `0.903`, F1 `0.875`, Spec `0.996` | **`t=0.70`: P `1.000`, R `0.839`, F1 `0.912`, Spec `1.000`** |
| **Loose coating** | `t=0.10`: P `0.877`, R `0.852`, F1 `0.864`, Spec `0.937` | `t=0.15`: P `0.892`, R `0.802`, F1 `0.845`, Spec `0.949` |
| **Coating defect** | Cannot reach R ≥ 0.80 (max F1 `0.721` at `t=0.05`, R `0.774`) | **`t=0.10`: P `0.824`, R `0.833`, F1 `0.828`, Spec `0.949`** |
| **Surface rust** | `t=0.05`: P `0.626`, R `0.808`, F1 `0.706`, Spec `0.773` | Cannot reach R ≥ 0.80 (max F1 `0.677` at `t=0.05`, R `0.609`, Spec `0.910`) |

---

## 5. Trade-Offs & Integration Notes

1. **Trade-offs**:
   - `best_v3.pt` runs at `imgsz=1024` (~`72 ms` per image on RTX 3050 Ti vs ~`41 ms` for `best.pt` at `imgsz=640`), which remains well within interactive web inspection latency.
   - `best.pt` retains higher mask AP50 on a few cosmetic/coating classes (`paint_damage`, `paint_flaking`, `paint_peeling`, `paint_solvent_pop`) and higher recall on `surface_rust` at `0.25`. Because `best.pt` remains listed in `models.json`, operators can switch to it in the `Model AI` dialog whenever needed.
2. **Compatibility**:
   - `cleanliness.check_model_classes()` recognizes all 17 classes in `best_v3.pt` (`17/17 known`, `0 unknown`), including `cargo_residue -> contamination`.
   - `server.py` keeps `_config['imgsz'] = None` by default so each model uses its checkpoint-native `imgsz` (`1024` for `best_v3.pt`, `640` for `best.pt`).
   - `CargoHold_AI_Project/code/dashboard/image-assessment.mjs` legacy fallback `cleaningTypes` updated to include `'cargo_residue'`.
