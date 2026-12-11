# -*- coding: utf-8 -*-
"""
Pipeline Tổng hợp Đa Nguồn Dữ liệu, Huấn luyện YOLO11m-seg trên Google Colab & Giữ lại best.pt
===============================================================================================
Kiến trúc đề xuất: Ultralytics YOLO11m-seg (Instance Segmentation) kết hợp:
  1. Hợp nhất Đa Nguồn (Hybrid Box-to-Polygon + Native Polygon + Binary Mask Converter + SAM-2)
  2. Tiền xử lý cân bằng sáng cục bộ CLAHE (khắc phục góc tối hầm hàng & lóa đèn pha)
  3. Bảo toàn & Sao lưu tự động trọng số gốc `best.pt` (kèm `last.pt`) lên Google Drive + Tải về máy
  4. Suy luận cắt lát (SAHI Tiled Inference) chạy trực tiếp từ `best.pt` (hoặc tùy chọn `.onnx`)

16 Nhóm mục tiêu chuẩn hóa (Unified Classes — giữ nguyên nhãn con gốc):
  0: surface_rust        - Gỉ sét bề mặt & gỉ vảy nặng (light/heavy/scale/pack rust)
  1: paint_peeling       - Sơn bong tróc mảng lớn (peeling / peel-off)
  2: paint_flaking       - Sơn bong vảy, bột hóa (flaking / chalking / spalling)
  3: paint_blistering    - Sơn phồng rộp (blistering / bubbling)
  4: paint_crack         - Nứt màng sơn (crack / complex crack)
  5: paint_sagging       - Sơn chảy xệ (sagging)
  6: paint_orange_peel   - Sơn da cam (orange peel)
  7: paint_scratches     - Xước màng sơn (scratches)
  8: paint_damage        - Hư hỏng/mất màng sơn (paint damage / coating loss)
  9: wet_area_water      - Vùng ướt, vũng nước đọng (water / wet surface / puddle)
 10: water_marks         - Vệt nước, vết nước (water marks / water stains)
 11: oil_marks           - Vết dầu mỡ (oil marks / oil stains)
 12: paint_pinholes      - Lỗ kim trên màng sơn (pinholes)
 13: paint_solvent_pop    - Bọt dung môi nổ (solvent pop)
 14: paint_dust_nibs     - Hạt bụi, sạn bám màng sơn (dust nibs)
 15: paint_fisheye       - Mắt cá, lõm tròn (fisheye / crater)

Hướng dẫn chạy trên Google Colab (GPU T4):
  1. Mở https://colab.research.google.com/ -> Chọn Runtime -> Change runtime type -> T4 GPU.
  2. Chạy tuần tự từ Bước 1 đến Bước 6 để tải toàn bộ bộ dữ liệu (Roboflow + Kaggle + Mask học thuật),
     quy đổi nhãn sang chuẩn YOLO11-seg, huấn luyện `yolo11m-seg.pt` và **giữ lại file `best.pt`**
     trực tiếp trong Google Drive (`/content/drive/MyDrive/CargoHold_AI_Project/best.pt`).
  3. Bước 7 & Bước 8 hỗ trợ nạp trực tiếp file `best.pt` (hoặc `.onnx` tùy chọn) để suy luận & chạy FastAPI.
"""

# ### Bước 1: Kết nối Google Drive & Cài đặt thư viện trên Google Colab
# Cài đặt đầy đủ `ultralytics`, `roboflow`, `kagglehub`, `sahi`, `albumentations` và `fastapi`.

# %%
import base64
from datetime import datetime
import glob
import os
import shutil
from pathlib import Path
from typing import Any
import yaml

# Mount Google Drive tự động khi chạy trên Google Colab
try:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_PROJECT_DIR = Path("/content/drive/MyDrive/CargoHold_AI_Project")
except ImportError:
    DRIVE_PROJECT_DIR = Path("./CargoHold_AI_Project")

DRIVE_PROJECT_DIR.mkdir(parents=True, exist_ok=True)
SAVED_WEIGHTS_DIR = DRIVE_PROJECT_DIR / "saved_weights"
SAVED_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

RAW_DATASETS_DIR = Path("/content/raw_datasets")
UNIFIED_DATASET_DIR = Path("/content/unified_cargo_hold_seg_dataset")

# Bỏ comment dòng dưới khi chạy trên ô lệnh đầu tiên của Google Colab:
# !pip install -q ultralytics roboflow kagglehub sahi albumentations onnx onnxslim onnxruntime-gpu fastapi uvicorn python-multipart


# ### Bước 2: Định nghĩa 16 Lớp Chuẩn hóa & Bảng Ánh xạ Nhãn Đa Nguồn (80+ nhãn gốc)
# Bảng `SOURCE_TO_UNIFIED_MAP` quy đổi toàn bộ tên lớp từ 25+ bộ dữ liệu Roboflow, Kaggle và Học thuật về 16 nhóm mục tiêu.

# %%
import cargo_hold_hybrid_upgrade as hybrid

# Một nguồn sự thật duy nhất: taxonomy + bảng ánh xạ nằm trong module hybrid.
# Pipeline chỉ alias lại để code cũ (merge/inference) chạy không đổi.
UNIFIED_CLASSES = hybrid.UNIFIED_CLASSES
UNIFIED_LABELS_VI = hybrid.UNIFIED_LABELS_VI

# Bảng ánh xạ dùng chung, đã chuẩn hoá tên lớp (lowercase, bỏ dấu câu).
SOURCE_TO_UNIFIED_MAP = hybrid.SOURCE_TO_UNIFIED_MAP


# ### Bước 3: Tải Tự động Các Bộ Dataset từ Roboflow Universe & Kaggle (`kagglehub`)
# Bao gồm đầy đủ dữ liệu cho 16 nhóm, đặc biệt bổ sung các bộ **Instance Segmentation** cho rỉ sét nặng và sơn bong tróc.

# %%
def download_all_source_datasets(
    roboflow_api_key: str,
    download_root: Path = RAW_DATASETS_DIR,
    include_kaggle: bool = True,
) -> list[Path]:
    """
    Tải tự động các bộ dữ liệu từ Roboflow Universe (định dạng yolov8 hỗ trợ cả box & polygon)
    và từ Kaggle qua kagglehub.
    """
    download_root.mkdir(parents=True, exist_ok=True)
    downloaded_dirs: list[Path] = []

    # 1. Tải các dự án từ Roboflow Universe
    if roboflow_api_key and roboflow_api_key != "YOUR_ROBOFLOW_API_KEY":
        from roboflow import Roboflow

        rf = Roboflow(api_key=roboflow_api_key)
        roboflow_projects = [
            # (workspace, project_slug, version, local_folder_name, description)
            ("data-tixsi", "coating-defect-final-glfiu", 1, "rf_coating_defect_final", "3.5k ảnh bong sơn, phồng rộp, gỉ sét, vết ố"),
            ("buildwellai", "paint-defects-u2wuj-sor3g", 1, "rf_paint_defects", "696 ảnh bong sơn Peel Off, phồng rộp, vết dầu/nước"),
            ("image-classification-jf9vm", "detection-ghu6i", 1, "rf_paint_peeling_seg", "Instance Segmentation vết bong tróc sơn (paint-peeling)"),
            ("corrosao", "corrosion-dataset-vinicius-segse", 2, "rf_corrosion_vinicius_seg", "978 ảnh Instance Segmentation gỉ sét & ăn mòn nặng"),
            ("icews", "water-puddles-f5tdo", 1, "rf_water_puddles", "400 ảnh vũng nước đọng mặt sàn"),
            ("scitskku", "bridge-damage-detection-leakage-27nbu", 1, "rf_water_leakage_seepage", "547 ảnh vệt nước thấm & rò rỉ trên vách"),
            ("fengkai-ncemj", "coal-and-gangue", 3, "rf_coal_and_gangue", "447 ảnh tàn dư than đá và xỉ than"),
            ("lime-a7j9v", "limestone-t0f7g", 2, "rf_limestone_seg", "Instance Segmentation đá vôi & cốt liệu rời"),
            ("hansol-hplqt", "clinker3-puk8t", 1, "rf_clinker_seg", "Instance Segmentation hạt clinker"),
            ("sinjar", "cement-skx7h", 1, "rf_cement_residue", "Tàn dư xi măng"),
        ]

        for workspace, project_slug, version_num, folder_name, desc in roboflow_projects:
            target_dir = download_root / folder_name
            try:
                print(f"[*] Đang tải Roboflow: {project_slug} (v{version_num}) - {desc}...")
                project = rf.workspace(workspace).project(project_slug)
                # Định dạng 'yolov8' trên Roboflow xuất giữ nguyên polygon nếu là dự án Segmentation
                project.version(version_num).download("yolov8", location=str(target_dir))
                downloaded_dirs.append(target_dir)
            except Exception as exc:
                print(f"[!] Cảnh báo: Không thể tải {workspace}/{project_slug} (v{version_num}): {exc}")

    # 2. Tải các bộ dữ liệu từ Kaggle (Không cần cấu hình file kaggle.json phức tạp với kagglehub)
    if include_kaggle:
        try:
            import kagglehub

            kaggle_datasets = [
                # Bộ 1: 1.976 ảnh vũng nước đọng & bề mặt ướt (water, wet surface)
                ("meraxes10/stagnantwaterdata", "kaggle_stagnant_water"),
                # Bộ 2: Phân vùng đa giác (Instance Segmentation) rỉ sét kim loại chi tiết
                ("mrifatrashid/rust-yolo12-version", "kaggle_rust_seg"),
            ]
            for kaggle_handle, local_name in kaggle_datasets:
                print(f"[*] Đang tải Kaggle Dataset: {kaggle_handle}...")
                cached_path = Path(kagglehub.dataset_download(kaggle_handle))
                target_dir = download_root / local_name
                if target_dir.exists():
                    shutil.rmtree(target_dir)
                shutil.copytree(cached_path, target_dir)
                downloaded_dirs.append(target_dir)
                print(f"[+] Đã sao lưu Kaggle {kaggle_handle} -> {target_dir}")
        except Exception as exc:
            print(f"[!] Bỏ qua tải tự động Kaggle (hãy kiểm tra kết nối mạng/kagglehub): {exc}")

    return downloaded_dirs


# ### Bước 3B: Công cụ Chuyển đổi Mask Nhị phân / RGB (MaVeCoDD & Ortiz et al.) sang Đa giác YOLO-seg
# Các bộ dữ liệu học thuật hàng hải như **MaVeCoDD** (Mendeley Data) hoặc **MAV Vessel Inspection** cung cấp ảnh gốc kèm ảnh mặt nạ (binary/RGB mask). Hàm dưới đây tự động trích xuất đường viền (`cv2.findContours`) thành file nhãn đa giác `.txt` chuẩn `YOLO11-seg`.

# %%
import cv2
import numpy as np


def convert_binary_mask_dataset_to_yolo_seg(
    raw_images_dir: Path,
    mask_images_dir: Path,
    output_yolo_dir: Path,
    target_class_name: str = "corrosion",
    min_contour_area: float = 36.0,
) -> Path:
    """
    Chuyển đổi bộ dữ liệu dạng cặp (Ảnh gốc + Ảnh Mask như MaVeCoDD / Ortiz CBC)
    sang cấu trúc thư mục YOLO-seg hoàn chỉnh kèm file data.yaml.
    """
    train_img_dir = output_yolo_dir / "train" / "images"
    train_lbl_dir = output_yolo_dir / "train" / "labels"
    train_img_dir.mkdir(parents=True, exist_ok=True)
    train_lbl_dir.mkdir(parents=True, exist_ok=True)

    converted_count = 0
    for img_path in sorted(raw_images_dir.glob("*.*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        mask_candidates = list(mask_images_dir.glob(f"{img_path.stem}.*"))
        if not mask_candidates:
            continue

        img = cv2.imread(str(img_path))
        mask = cv2.imread(str(mask_candidates[0]), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue

        h, w = img.shape[:2]
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        _, thresh = cv2.threshold(mask, 15, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        poly_lines = []
        for cnt in contours:
            if cv2.contourArea(cnt) < min_contour_area:
                continue
            epsilon = 0.002 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            if len(approx) < 3:
                continue
            pts = approx.reshape(-1, 2)
            norm_coords = []
            for px, py in pts:
                norm_coords.append(f"{np.clip(px / w, 0.0, 1.0):.6f}")
                norm_coords.append(f"{np.clip(py / h, 0.0, 1.0):.6f}")
            poly_lines.append("0 " + " ".join(norm_coords) + "\n")

        if poly_lines:
            shutil.copy2(img_path, train_img_dir / img_path.name)
            with open(train_lbl_dir / f"{img_path.stem}.txt", "w", encoding="utf-8") as lf:
                lf.writelines(poly_lines)
            converted_count += 1

    yaml_cfg = {
        "path": str(output_yolo_dir.resolve()),
        "train": "train/images",
        "val": "train/images",
        "names": {0: target_class_name},
    }
    with open(output_yolo_dir / "data.yaml", "w", encoding="utf-8") as yf:
        yaml.safe_dump(yaml_cfg, yf, sort_keys=False)

    print(f"[+] Đã chuyển đổi {converted_count} ảnh Mask sang YOLO-seg tại: {output_yolo_dir}")
    return output_yolo_dir


# ### Bước 4: Hợp nhất Dữ liệu Đa Nguồn & Tự động Chuẩn hóa Box-sang-Polygon cho `YOLO11m-seg`
# - Tự động phát hiện dòng nhãn 4 số (`len(coords) == 4`) và chuyển thành đa giác 4 đỉnh chuẩn hóa (`x1 y1 x2 y1 x2 y2 x1 y2`), đồng thời giữ nguyên 100% độ chi tiết của các nhãn đa giác sẵn có.

# %%
def _bbox_xywh_to_polygon_coords(cx: float, cy: float, bw: float, bh: float) -> list[str]:
    """Chuyển khung chữ nhật chuẩn hóa (cx, cy, w, h) sang đa giác 4 đỉnh (x1,y1, x2,y1, x2,y2, x1,y2)."""
    x1 = float(np.clip(cx - bw / 2.0, 0.0, 1.0))
    y1 = float(np.clip(cy - bh / 2.0, 0.0, 1.0))
    x2 = float(np.clip(cx + bw / 2.0, 0.0, 1.0))
    y2 = float(np.clip(cy + bh / 2.0, 0.0, 1.0))
    return [f"{x1:.6f}", f"{y1:.6f}", f"{x2:.6f}", f"{y1:.6f}", f"{x2:.6f}", f"{y2:.6f}", f"{x1:.6f}", f"{y2:.6f}"]


def apply_clahe_lighting_normalization(img_bgr: np.ndarray) -> np.ndarray:
    """
    Cân bằng sáng thích nghi cục bộ (CLAHE) trên kênh L (không gian màu LAB).
    Giúp làm nổi bật đường viền sơn bong tróc trên nền thép tối và giảm lóa đèn trong hầm tàu.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    merged_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def merge_and_remap_yolo_datasets(
    source_dirs: list[Path],
    output_dir: Path,
    convert_boxes_to_polygons: bool = True,
    apply_clahe_preprocessing: bool = False,
) -> Path:
    """
    Hợp nhất tất cả các bộ dữ liệu về 16 lớp chuẩn hóa, hỗ trợ cả YOLO11-seg (Polygon) và YOLO11 (Box).
    Tự động tìm kiếm file data.yaml hoặc cấu trúc thư mục ảnh/nhãn phẳng (như bộ Stagnant Water Kaggle).
    """
    for split in ["train", "valid", "test"]:
        (output_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    stats = {class_id: 0 for class_id in UNIFIED_CLASSES}
    total_images_copied = 0

    for src_dir in source_dirs:
        if not src_dir.exists():
            continue

        yaml_candidates = list(src_dir.rglob("data.yaml"))
        id_to_name: dict[int, str] = {}
        dataset_root = src_dir

        if yaml_candidates:
            yaml_path = yaml_candidates[0]
            dataset_root = yaml_path.parent
            with open(yaml_path, "r", encoding="utf-8") as f:
                data_cfg = yaml.safe_load(f) or {}
            src_names = data_cfg.get("names", [])
            if isinstance(src_names, dict):
                id_to_name = {int(k): str(v) for k, v in src_names.items()}
            elif isinstance(src_names, list):
                id_to_name = {idx: str(name) for idx, name in enumerate(src_names)}
        else:
            if "stagnant" in src_dir.name.lower():
                id_to_name = {0: "water", 1: "wet surface"}
            else:
                print(f"[!] Bỏ qua {src_dir} vì không tìm thấy data.yaml")
                continue

        prefix = src_dir.name

        split_mappings = [
            ("train", ["train", "training"]),
            ("valid", ["valid", "val", "validation"]),
            ("test", ["test", "testing"]),
        ]

        found_standard_splits = False
        for target_split, candidate_names in split_mappings:
            for cand in candidate_names:
                src_img_dir = dataset_root / cand / "images"
                src_lbl_dir = dataset_root / cand / "labels"
                if src_img_dir.exists() and src_lbl_dir.exists():
                    found_standard_splits = True
                    _process_label_folder(
                        src_img_dir=src_img_dir,
                        src_lbl_dir=src_lbl_dir,
                        out_img_dir=output_dir / target_split / "images",
                        out_lbl_dir=output_dir / target_split / "labels",
                        id_to_name=id_to_name,
                        prefix=prefix,
                        convert_boxes_to_polygons=convert_boxes_to_polygons,
                        apply_clahe=apply_clahe_preprocessing,
                        stats=stats,
                    )

        if not found_standard_splits:
            all_txt_files = [
                p for p in dataset_root.rglob("*.txt")
                if p.name.lower() not in {"readme.txt", "classes.txt", "readme.dataset.txt", "readme.roboflow.txt"}
            ]
            for idx, lbl_file in enumerate(sorted(all_txt_files)):
                target_split = "valid" if (idx % 7 == 0) else "train"
                _process_single_label_file(
                    lbl_file=lbl_file,
                    src_img_dir=lbl_file.parent,
                    out_img_dir=output_dir / target_split / "images",
                    out_lbl_dir=output_dir / target_split / "labels",
                    id_to_name=id_to_name,
                    prefix=prefix,
                    convert_boxes_to_polygons=convert_boxes_to_polygons,
                    apply_clahe=apply_clahe_preprocessing,
                    stats=stats,
                )

    for split in ["train", "valid", "test"]:
        total_images_copied += len(list((output_dir / split / "images").glob("*.*")))

    unified_yaml = {
        "path": str(output_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": UNIFIED_CLASSES,
    }
    unified_yaml_path = output_dir / "cargo_hold_unified_seg.yaml"
    with open(unified_yaml_path, "w", encoding="utf-8") as yf:
        yaml.safe_dump(unified_yaml, yf, sort_keys=False, allow_unicode=True)

    print(f"\n[+] HOÀN TẤT HỢP NHẤT {total_images_copied} ẢNH VÀO: {output_dir}")
    for cid, count in stats.items():
        print(f"    - Lớp {cid} ({UNIFIED_CLASSES[cid]}): {count} mẫu nhãn (instances)")
    return unified_yaml_path


def _process_label_folder(
    src_img_dir: Path,
    src_lbl_dir: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    id_to_name: dict[int, str],
    prefix: str,
    convert_boxes_to_polygons: bool,
    apply_clahe: bool,
    stats: dict[int, int],
) -> None:
    for lbl_file in sorted(src_lbl_dir.glob("*.txt")):
        _process_single_label_file(
            lbl_file=lbl_file,
            src_img_dir=src_img_dir,
            out_img_dir=out_img_dir,
            out_lbl_dir=out_lbl_dir,
            id_to_name=id_to_name,
            prefix=prefix,
            convert_boxes_to_polygons=convert_boxes_to_polygons,
            apply_clahe=apply_clahe,
            stats=stats,
        )


def _process_single_label_file(
    lbl_file: Path,
    src_img_dir: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    id_to_name: dict[int, str],
    prefix: str,
    convert_boxes_to_polygons: bool,
    apply_clahe: bool,
    stats: dict[int, int],
) -> None:
    new_lines: list[str] = []
    with open(lbl_file, "r", encoding="utf-8", errors="ignore") as lf:
        for line in lf:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                old_id = int(float(parts[0]))
            except ValueError:
                continue

            raw_name = hybrid.normalize_class_name(id_to_name.get(old_id, ""))
            new_id = SOURCE_TO_UNIFIED_MAP.get(raw_name, None)
            if new_id is None:
                continue

            coords = parts[1:]
            if len(coords) == 4 and convert_boxes_to_polygons:
                cx, cy, bw, bh = [float(v) for v in coords]
                if bw <= 0.0 or bh <= 0.0:
                    continue
                poly_coords = _bbox_xywh_to_polygon_coords(cx, cy, bw, bh)
                new_lines.append(f"{new_id} " + " ".join(poly_coords) + "\n")
            else:
                new_lines.append(f"{new_id} " + " ".join(coords) + "\n")

            stats[new_id] += 1

    if not new_lines:
        return

    stem = lbl_file.stem
    matching_imgs = [
        p for p in src_img_dir.glob(f"{stem}.*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ]
    if not matching_imgs:
        return

    img_file = matching_imgs[0]
    new_img_name = f"{prefix}_{img_file.name}"
    new_lbl_name = f"{prefix}_{lbl_file.name}"
    dst_img_path = out_img_dir / new_img_name

    if apply_clahe:
        img_bgr = cv2.imread(str(img_file))
        if img_bgr is not None:
            enhanced = apply_clahe_lighting_normalization(img_bgr)
            cv2.imwrite(str(dst_img_path), enhanced)
        else:
            shutil.copy2(img_file, dst_img_path)
    else:
        shutil.copy2(img_file, dst_img_path)

    with open(out_lbl_dir / new_lbl_name, "w", encoding="utf-8") as out_lf:
        out_lf.writelines(new_lines)


# ### Bước 4B (Tùy chọn Nâng cao trên Colab GPU): Tinh chỉnh Khung Box thành Mặt nạ Đa giác Bám Biên bằng `SAM-2`
# Nếu bạn muốn các ảnh vốn chỉ có nhãn khung chữ nhật (như `coating-defect-final`) có mặt nạ đa giác bám sát từng vết sơn bong tróc như vẽ tay, hãy gọi hàm `refine_bboxes_with_sam2_on_colab` trước khi gộp.

# %%
def refine_bboxes_with_sam2_on_colab(
    dataset_images_dir: Path,
    sam_model: str = "sam2_b.pt",
    det_model: str = "yolo11m.pt",
) -> None:
    """
    Sử dụng công cụ auto_annotate của Ultralytics (kết hợp YOLO + SAM-2) trên GPU Colab
    để tự động sinh nhãn đa giác (Instance Segmentation) bám sát biên dạng khuyết tật.
    """
    from ultralytics.data.annotator import auto_annotate

    output_seg_labels = dataset_images_dir.parent / "labels_sam2_seg"
    auto_annotate(
        data=str(dataset_images_dir),
        det_model=det_model,
        sam_model=sam_model,
        output_dir=str(output_seg_labels),
    )
    print(f"[+] Đã sinh mặt nạ đa giác SAM-2 tại: {output_seg_labels}")


# ### Bước 5: Huấn luyện Mô hình Phân vùng Thực thể `YOLO11m-seg` & Tự động Giữ lại File `best.pt`
# - Sử dụng trọng số gốc **`yolo11m-seg.pt`** (Instance Segmentation) để học biên dạng răng cưa của vết sơn bong tróc và gỉ vảy dọc dầm thép.
# - Ngay khi huấn luyện xong (hoặc sau mỗi chu kỳ), hàm tự động **giữ lại và sao lưu file `best.pt`** ra thư mục chính trên Google Drive (`/content/drive/MyDrive/CargoHold_AI_Project/best.pt`) và tạo thêm bản sao có gắn nhãn thời gian trong `saved_weights/` để không bao giờ bị ghi đè hay thất lạc khi Colab ngắt kết nối.

# %%
def preserve_best_pt_weights(
    run_dir: Path | None = None,
    download_to_local_pc: bool = False,
) -> Path:
    """
    Tìm file `best.pt` mới nhất từ thư mục huấn luyện, sao lưu cố định về:
      1. `/content/drive/MyDrive/CargoHold_AI_Project/best.pt` (Đường dẫn chuẩn cố định)
      2. `/content/drive/MyDrive/CargoHold_AI_Project/saved_weights/best_yolo11m_seg_<timestamp>.pt` (Bản lưu lịch sử)
      3. Tùy chọn tải trực tiếp file `best.pt` về máy tính cá nhân qua trình duyệt Colab.
    """
    candidate_paths: list[Path] = []
    if run_dir and ( Path(run_dir) / "weights" / "best.pt" ).exists():
        candidate_paths.append(Path(run_dir) / "weights" / "best.pt")
    else:
        found = sorted(
            (DRIVE_PROJECT_DIR / "runs").rglob("best.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        candidate_paths.extend(found)

    if not candidate_paths:
        raise FileNotFoundError(
            f"Không tìm thấy file best.pt trong {DRIVE_PROJECT_DIR / 'runs'}. Hãy kiểm tra lại tiến trình train."
        )

    src_best_pt = candidate_paths[0]
    primary_best_pt = DRIVE_PROJECT_DIR / "best.pt"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    versioned_best_pt = SAVED_WEIGHTS_DIR / f"best_yolo11m_seg_{timestamp}.pt"

    # 1. Sao lưu ra file best.pt chính ở thư mục gốc dự án Google Drive
    shutil.copy2(src_best_pt, primary_best_pt)
    # 2. Sao lưu bản lịch sử để tránh bị ghi đè ở các lần train sau
    shutil.copy2(src_best_pt, versioned_best_pt)

    # 3. Sao lưu kèm last.pt (nếu có) để phục vụ Resume hoặc Fine-tune tiếp
    src_last_pt = src_best_pt.parent / "last.pt"
    if src_last_pt.exists():
        shutil.copy2(src_last_pt, DRIVE_PROJECT_DIR / "last.pt")

    size_mb = primary_best_pt.stat().st_size / (1024 * 1024)
    print(f"\n[✓] ĐÃ GIỮ LẠI & SAO LƯU AN TOÀN FILE best.pt ({size_mb:.2f} MB):")
    print(f"    -> Bản chính cố định : {primary_best_pt}")
    print(f"    -> Bản lưu theo ngày : {versioned_best_pt}")

    # 4. Tải trực tiếp file best.pt về máy tính nếu người dùng yêu cầu trên Google Colab
    if download_to_local_pc:
        try:
            from google.colab import files
            print("[*] Đang tải trực tiếp file best.pt về máy tính của bạn...")
            files.download(str(primary_best_pt))
        except ImportError:
            print("[i] Không chạy trong giao diện Google Colab nên bỏ qua lệnh files.download().")

    return primary_best_pt


def build_resume_kwargs(
    checkpoint: str | Path,
    data_yaml_path: Path,
    device: str | int | None = None,
) -> dict[str, Any]:
    """Kwargs cho ``model.train()`` khi resume.

    ``resume=<path>`` chứ không phải ``resume=True``: Ultralytics coi ``True`` là
    "tự tìm" và gọi ``get_latest_run()``, vốn quét ``./**/last*.pt``. Run thật nằm
    trên Drive nên sẽ không thấy (FileNotFoundError) hoặc bắt nhầm run khác.
    Truyền path thì ``check_resume`` dùng đúng checkpoint đó.
    """
    kwargs: dict[str, Any] = {"resume": str(checkpoint), "data": str(data_yaml_path)}
    if device is not None:
        kwargs["device"] = device
    return kwargs


def train_cargo_hold_model(
    data_yaml_path: Path,
    model_weights: str = "yolo11m-seg.pt",
    epochs: int = 120,
    imgsz: int = 640,
    batch_size: int = 16,
    resume_checkpoint: str | None = None,
    download_best_pt_when_done: bool = False,
    device: str | int | None = None,
) -> tuple[Any, Path]:
    """
    Huấn luyện YOLO11m-seg tối ưu cho phát hiện & phân vùng bề mặt hầm hàng tàu biển,
    đồng thời tự động giữ lại và sao lưu file `best.pt` ngay khi hoàn tất.
    """
    from ultralytics import YOLO

    if resume_checkpoint and Path(resume_checkpoint).exists():
        print(f"[*] Tiếp tục huấn luyện (Resume) từ checkpoint: {resume_checkpoint}")
        model = YOLO(resume_checkpoint)
        results = model.train(
            **build_resume_kwargs(resume_checkpoint, data_yaml_path, device)
        )
    else:
        model = YOLO(model_weights)
        train_kwargs = dict(
            data=str(data_yaml_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            project=str(DRIVE_PROJECT_DIR / "runs"),
            name="yolo11m_seg_cargo_hold",
            exist_ok=True,
            save=True,              # Luôn bật lưu checkpoint best.pt và last.pt
            save_period=5,          # Tự động lưu checkpoint mỗi 5 epochs vào Google Drive
            patience=25,
            optimizer="AdamW",
            lr0=5e-4,               # Learning rate ổn định cho bài toán phân vùng kết cấu bề mặt
            lrf=0.01,
            cos_lr=True,
            overlap_mask=True,      # Cho phép mask sơn bong tróc và mask rỉ sét chồng lên nhau
            mask_ratio=4,
            mosaic=1.0,
            close_mosaic=15,        # Tắt mosaic ở 15 epochs cuối để tinh chỉnh biên dạng mask thật
            mixup=0.15,
            copy_paste=0.35,        # Tăng cường dữ liệu cấp thực thể (Instance Copy-Paste)
            hsv_h=0.015,
            hsv_s=0.65,
            hsv_v=0.50,             # Biến thiên độ sáng mạnh để thích nghi vùng tối trong hầm tàu
            degrees=25.0,           # Xoay góc +/-25 độ giúp bắt tốt gỉ sét dọc sườn/dầm nghiêng
            scale=0.6,              # Multi-scale giúp nhận diện từ đốm gỉ nhỏ đến mảng bong sơn lớn
            fliplr=0.5,
            flipud=0.2,
        )
        if device is not None:
            # Explicit device keeps Ultralytics off a silent CPU fallback.
            train_kwargs["device"] = device
        results = model.train(**train_kwargs)

    run_save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else None
    saved_best_pt = preserve_best_pt_weights(
        run_dir=run_save_dir,
        download_to_local_pc=download_best_pt_when_done,
    )
    return results, saved_best_pt


# ### Bước 6: Kiểm định `best.pt` & Tùy chọn Xuất Bổ sung sang ONNX (Vẫn Giữ Nguyên `best.pt`)
# - Bạn có thể dùng **trực tiếp file `best.pt`** cho mọi tác vụ suy luận, chấm điểm hoặc huấn luyện tiếp (Fine-tuning) ở Bước 7 & Bước 8 mà **không bắt buộc** phải chuyển sang ONNX.
# - Nếu cần xuất thêm bản `.onnx`, hàm `export_model_to_onnx_preserving_best_pt` đảm bảo giữ nguyên 100% file `best.pt` gốc và tạo thêm file `.onnx` độc lập bên cạnh.

# %%
def export_model_to_onnx_preserving_best_pt(
    pt_weights_path: str | Path = DRIVE_PROJECT_DIR / "best.pt",
    imgsz: int = 640,
    dynamic_batch: bool = False,
    half_fp16: bool = False,
) -> dict[str, str]:
    """
    Giữ nguyên file trọng số gốc `best.pt` và xuất thêm một bản `.onnx` song song.
    Trả về đường dẫn của cả `best.pt` và `cargo_hold_yolo11m_seg.onnx`.
    """
    from ultralytics import YOLO

    pt_path = Path(pt_weights_path)
    if not pt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file trọng số PyTorch tại: {pt_path}")

    # Đảm bảo bản sao best.pt ở thư mục gốc dự án luôn được giữ lại trước khi export
    kept_best_pt = DRIVE_PROJECT_DIR / "best.pt"
    if pt_path.resolve() != kept_best_pt.resolve():
        shutil.copy2(pt_path, kept_best_pt)

    model = YOLO(str(kept_best_pt))
    exported_onnx = model.export(
        format="onnx",
        imgsz=imgsz,
        simplify=True,
        opset=17,
        dynamic=dynamic_batch,
        half=half_fp16,
    )
    dest_onnx = DRIVE_PROJECT_DIR / "cargo_hold_yolo11m_seg.onnx"
    shutil.copy2(exported_onnx, dest_onnx)

    print(f"[✓] Đã giữ nguyên file PyTorch gốc : {kept_best_pt}")
    print(f"[+] Đã xuất bổ sung file ONNX tại   : {dest_onnx}")
    return {
        "best_pt_path": str(kept_best_pt),
        "onnx_path": str(dest_onnx),
    }


# ### Bước 7: Động cơ Suy luận Đa Năng — Chạy Trực tiếp File `best.pt` (PyTorch) hoặc `.onnx`
# - **Mặc định ưu tiên nạp trực tiếp `best.pt`** bằng Ultralytics `YOLO("best.pt")` kết hợp tiền xử lý **CLAHE** và cắt lát **SAHI Tiled Inference** để giữ độ chính xác mặt nạ đa giác cao nhất và dễ dàng fine-tune thêm dữ liệu mới.
# - Vẫn hỗ trợ nạp file `.onnx` tự động nếu đường dẫn truyền vào có đuôi `.onnx`.

# %%
class CargoHoldUnifiedEngine:
    """
    Động cơ suy luận hợp nhất hỗ trợ nạp trực tiếp:
      - File trọng số PyTorch `best.pt` (Mặc định khuyến nghị)
      - Hoặc file `cargo_hold_yolo11m_seg.onnx` (ONNX Runtime)
    Tích hợp sẵn cân bằng sáng CLAHE, cắt lát SAHI (25% overlap) và tính % diện tích theo Pixel Mask.
    """

    def __init__(
        self,
        model_path: str | Path = "best.pt",
        conf_threshold: float = 0.28,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        use_clahe: bool = True,
    ):
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.use_clahe = use_clahe
        self.backend = "pt" if self.model_path.suffix.lower() == ".pt" else "onnx"

        if self.backend == "pt":
            from ultralytics import YOLO
            self.pt_model = YOLO(str(self.model_path))
            self.onnx_session = None
            self.is_segmentation = True
            print(f"[+] Đã nạp trực tiếp mô hình PyTorch (best.pt): {self.model_path}")
        else:
            import onnxruntime as ort
            available_providers = ort.get_available_providers()
            providers = [
                p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if p in available_providers
            ]
            self.onnx_session = ort.InferenceSession(str(self.model_path), providers=providers)
            self.input_name = self.onnx_session.get_inputs()[0].name
            self.is_segmentation = len(self.onnx_session.get_outputs()) >= 2
            self.pt_model = None
            print(f"[+] Đã nạp mô hình ONNX Runtime: {self.model_path}")

    def _infer_single_patch_pt(self, patch_bgr: np.ndarray) -> list[dict[str, Any]]:
        """Chạy suy luận trực tiếp bằng file `best.pt` trên một vùng ảnh và trích xuất cả Box lẫn Polygon Mask."""
        work_img = apply_clahe_lighting_normalization(patch_bgr) if self.use_clahe else patch_bgr
        ph, pw = work_img.shape[:2]

        results = self.pt_model.predict(
            source=work_img,
            imgsz=self.input_size,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            retina_masks=True,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        masks_xy = res.masks.xy if (res.masks is not None and hasattr(res.masks, "xy")) else None

        detections: list[dict[str, Any]] = []
        for idx, (box, cid, conf) in enumerate(zip(boxes_xyxy, cls_ids, confs)):
            x1, y1, x2, y2 = [float(v) for v in box]
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(pw), x2), min(float(ph), y2)
            if x2 <= x1 or y2 <= y1:
                continue

            mask_area_px = (x2 - x1) * (y2 - y1)
            polygon_xy: list[list[float]] = []

            if masks_xy is not None and idx < len(masks_xy):
                pts = masks_xy[idx]
                if len(pts) >= 3:
                    cnt = np.array(pts, dtype=np.float32).reshape((-1, 1, 2))
                    poly_area = float(cv2.contourArea(cnt))
                    if poly_area > 0:
                        mask_area_px = poly_area
                    polygon_xy = [[round(float(px), 1), round(float(py), 1)] for px, py in pts]

            detections.append({
                "class_id": int(cid),
                "confidence": float(conf),
                "bbox": [x1, y1, x2, y2],
                "mask_area_px": float(mask_area_px),
                "polygon_xy": polygon_xy,
            })
        return detections

    def _preprocess_tile_onnx(self, img_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        work_img = apply_clahe_lighting_normalization(img_bgr) if self.use_clahe else img_bgr
        h, w = work_img.shape[:2]
        scale = min(self.input_size / h, self.input_size / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(work_img, (nw, nh), interpolation=cv2.INTER_LINEAR)

        pad_h = (self.input_size - nh) // 2
        pad_w = (self.input_size - nw) // 2
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized

        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]
        return np.ascontiguousarray(blob), scale, (pad_w, pad_h)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))

    def _infer_single_patch_onnx(self, patch_bgr: np.ndarray) -> list[dict[str, Any]]:
        """Chạy ONNX Runtime trên một vùng ảnh đơn lẻ, giải mã cả Box và Mask."""
        blob, scale, (pad_w, pad_h) = self._preprocess_tile_onnx(patch_bgr)
        outputs = self.onnx_session.run(None, {self.input_name: blob})
        preds = np.squeeze(outputs[0]).T

        num_classes = len(UNIFIED_CLASSES)
        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4 : 4 + num_classes]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)

        keep = confidences >= self.conf_threshold
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        class_ids = class_ids[keep]
        confidences = confidences[keep]
        mask_coeffs = preds[keep, 4 + num_classes :] if self.is_segmentation else None
        proto_masks = np.squeeze(outputs[1]) if self.is_segmentation else None

        ph, pw = patch_bgr.shape[:2]
        detections: list[dict[str, Any]] = []

        for idx, (box, cid, conf) in enumerate(zip(boxes_xywh, class_ids, confidences)):
            cx, cy, bw, bh = box
            x1 = max(0.0, (cx - bw / 2.0 - pad_w) / scale)
            y1 = max(0.0, (cy - bh / 2.0 - pad_h) / scale)
            x2 = min(float(pw), (cx + bw / 2.0 - pad_w) / scale)
            y2 = min(float(ph), (cy + bh / 2.0 - pad_h) / scale)
            if x2 <= x1 or y2 <= y1:
                continue

            mask_area_px = (x2 - x1) * (y2 - y1)
            polygon_xy: list[list[float]] = []

            if self.is_segmentation and mask_coeffs is not None and proto_masks is not None:
                coeff = mask_coeffs[idx]
                proto_h, proto_w = proto_masks.shape[1:]
                raw_mask = self._sigmoid(np.matmul(coeff, proto_masks.reshape(32, -1))).reshape(proto_h, proto_w)

                ratio_m = proto_w / float(self.input_size)
                mx1 = max(0, int((cx - bw / 2.0) * ratio_m))
                my1 = max(0, int((cy - bh / 2.0) * ratio_m))
                mx2 = min(proto_w, int((cx + bw / 2.0) * ratio_m))
                my2 = min(proto_h, int((cy + bh / 2.0) * ratio_m))

                cropped_mask = np.zeros_like(raw_mask)
                cropped_mask[my1:my2, mx1:mx2] = raw_mask[my1:my2, mx1:mx2]
                bin_mask = (cropped_mask > 0.5).astype(np.uint8)

                active_proto_px = float(np.sum(bin_mask))
                if active_proto_px > 0:
                    mask_area_px = active_proto_px / ((ratio_m * scale) ** 2)
                    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        largest_cnt = max(contours, key=cv2.contourArea)
                        pts = largest_cnt.reshape(-1, 2)
                        for px, py in pts:
                            ox = float(np.clip((px / ratio_m - pad_w) / scale, x1, x2))
                            oy = float(np.clip((py / ratio_m - pad_h) / scale, y1, y2))
                            polygon_xy.append([round(ox, 1), round(oy, 1)])

            detections.append({
                "class_id": int(cid),
                "confidence": float(conf),
                "bbox": [x1, y1, x2, y2],
                "mask_area_px": float(mask_area_px),
                "polygon_xy": polygon_xy,
            })
        return detections

    def _infer_single_patch(self, patch_bgr: np.ndarray) -> list[dict[str, Any]]:
        if self.backend == "pt":
            return self._infer_single_patch_pt(patch_bgr)
        return self._infer_single_patch_onnx(patch_bgr)

    def predict(
        self,
        img_bgr: np.ndarray,
        use_sliced_inference: bool = True,
        overlap_ratio: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Dự đoán kết hợp toàn cảnh (Full-frame) cho mảng bong sơn lớn và cắt lát (SAHI) cho khuyết tật nhỏ."""
        h, w = img_bgr.shape[:2]
        raw_detections: list[dict[str, Any]] = []

        # 1. Quét toàn cảnh để bắt các mảng sơn bong tróc lớn hoặc dải rỉ sét dọc khung sườn
        raw_detections.extend(self._infer_single_patch(img_bgr))

        # 2. Quét cắt lát SAHI (chồng lấp 25%) để bắt chi tiết vụn hàng hóa, vảy gỉ và phồng rộp nhỏ
        if use_sliced_inference and (h > self.input_size or w > self.input_size):
            stride = int(self.input_size * (1.0 - overlap_ratio))
            for y0 in range(0, max(1, h - self.input_size + stride), stride):
                for x0 in range(0, max(1, w - self.input_size + stride), stride):
                    y1 = min(h, y0 + self.input_size)
                    x1 = min(w, x0 + self.input_size)
                    y0_adj = max(0, y1 - self.input_size)
                    x0_adj = max(0, x1 - self.input_size)

                    tile = img_bgr[y0_adj:y1, x0_adj:x1]
                    tile_dets = self._infer_single_patch(tile)
                    for det in tile_dets:
                        bx1, by1, bx2, by2 = det["bbox"]
                        shifted_poly = [
                            [round(px + x0_adj, 1), round(py + y0_adj, 1)]
                            for px, py in det.get("polygon_xy", [])
                        ]
                        raw_detections.append({
                            "class_id": det["class_id"],
                            "confidence": det["confidence"],
                            "bbox": [bx1 + x0_adj, by1 + y0_adj, bx2 + x0_adj, by2 + y0_adj],
                            "mask_area_px": det["mask_area_px"],
                            "polygon_xy": shifted_poly,
                        })

        if not raw_detections:
            return []

        final_detections: list[dict[str, Any]] = []
        for cid in UNIFIED_CLASSES:
            cls_dets = [d for d in raw_detections if d["class_id"] == cid]
            if not cls_dets:
                continue
            boxes_xywh = [
                [d["bbox"][0], d["bbox"][1], d["bbox"][2] - d["bbox"][0], d["bbox"][3] - d["bbox"][1]]
                for d in cls_dets
            ]
            scores = [d["confidence"] for d in cls_dets]
            indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, self.conf_threshold, self.iou_threshold)
            if len(indices) > 0:
                for idx in np.array(indices).flatten():
                    d = cls_dets[int(idx)]
                    bx1, by1, bx2, by2 = [round(v, 1) for v in d["bbox"]]
                    area_pct = round(min(100.0, (d["mask_area_px"] / (w * h)) * 100.0), 3)
                    final_detections.append({
                        "class_id": cid,
                        "class_code": UNIFIED_CLASSES[cid],
                        "class_name_vi": UNIFIED_LABELS_VI[cid],
                        "confidence": round(d["confidence"], 4),
                        "bbox_xyxy": [bx1, by1, bx2, by2],
                        "polygon_xy": d.get("polygon_xy", []),
                        "area_percentage": area_pct,
                    })

        return final_detections

    @staticmethod
    def draw_annotations(img_bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
        """Vẽ cả lớp phủ đa giác bán trong suốt (Polygon Mask) và khung Bounding Box lên ảnh."""
        palette = {
            0: (0, 0, 230),      # Đỏ: Gỉ sét bề mặt & gỉ vảy nặng
            1: (204, 0, 204),    # Tím: Sơn bong tróc mảng lớn
            2: (255, 0, 255),    # Hồng: Sơn bong vảy / bột hóa
            3: (0, 128, 255),    # Cam: Sơn phồng rộp
            4: (0, 255, 255),    # Vàng: Nứt màng sơn
            5: (0, 165, 255),    # Cam đậm: Sơn chảy xệ
            6: (0, 215, 255),    # Vàng cam: Sơn da cam
            7: (255, 255, 0),    # Xanh cyan: Xước màng sơn
            8: (255, 0, 0),      # Xanh dương: Hư hỏng màng sơn
            9: (255, 150, 0),    # Xanh nhạt: Vùng ướt / nước đọng
            10: (255, 255, 128), # Cyan nhạt: Vệt nước / vết nước
            11: (0, 180, 180),   # Vàng sẫm: Vết dầu mỡ
            12: (0, 128, 0),     # Xanh lá: Lỗ kim (pinholes)
            13: (128, 128, 0),   # Teal: Bọt dung môi nổ (solvent pop)
            14: (0, 64, 128),    # Nâu: Hạt bụi/sạn (dust nibs)
            15: (128, 0, 128),   # Tím sẫm: Mắt cá (fisheye)
        }
        annotated = img_bgr.copy()
        overlay = img_bgr.copy()

        for det in detections:
            cid = det["class_id"]
            color = palette.get(cid, (0, 255, 0))
            poly = det.get("polygon_xy", [])
            if len(poly) >= 3:
                pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [pts], color)
                cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)

        cv2.addWeighted(overlay, 0.32, annotated, 0.68, 0, annotated)

        for det in detections:
            cid = det["class_id"]
            x1, y1, x2, y2 = [int(v) for v in det["bbox_xyxy"]]
            color = palette.get(cid, (0, 255, 0))
            label = f"{UNIFIED_CLASSES[cid]} ({det['confidence']*100:.0f}% | {det['area_percentage']:.2f}%)"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated, label, (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA
            )
        return annotated


# Giữ bí danh tương thích ngược
CargoHoldONNXEngine = CargoHoldUnifiedEngine


# ### Bước 8: Khởi tạo Web Server REST API với FastAPI — Hỗ trợ Trực tiếp `best.pt`
# - Mặc định Server tự động ưu tiên tìm và nạp **`best.pt`** (hoặc tự động chuyển sang `.onnx` nếu chỉ có file `.onnx`).
# - Chạy trên máy chủ: `uvicorn cargo_hold_yolo_colab_pipeline:app --host 0.0.0.0 --port 8000`

# %%
def create_fastapi_inspection_app(
    model_path: str = "best.pt",
    fallback_onnx_path: str = "cargo_hold_yolo11m_seg.onnx",
):
    """Tạo ứng dụng FastAPI phục vụ kiểm tra ảnh hầm hàng bằng trực tiếp file `best.pt` (hoặc `.onnx`)."""
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware

    app = FastAPI(
        title="Cargo Hold Inspection AI Server (YOLO11m-seg best.pt / ONNX)",
        description="API phát hiện & phân vùng đa giác 16 nhóm khuyết tật & tàn dư hầm hàng tàu biển",
        version="2.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    engine_instance: dict[str, CargoHoldUnifiedEngine] = {}

    @app.on_event("startup")
    def load_engine():
        candidates = [
            Path(model_path),
            DRIVE_PROJECT_DIR / "best.pt",
            Path(fallback_onnx_path),
            DRIVE_PROJECT_DIR / "cargo_hold_yolo11m_seg.onnx",
        ]
        for cand in candidates:
            if cand.exists():
                engine_instance["model"] = CargoHoldUnifiedEngine(cand)
                print(f"[+] Server đã nạp thành công mô hình: {cand}")
                return
        print(f"[!] Chưa tìm thấy file {model_path} hoặc {fallback_onnx_path}. Hãy đặt file best.pt vào cùng thư mục.")

    @app.post("/api/v1/inspect-hold")
    async def inspect_cargo_hold(
        file: UploadFile = File(...),
        use_sliced_inference: bool = Form(True),
        conf_threshold: float = Form(0.28),
        return_annotated_image: bool = Form(True),
    ):
        if "model" not in engine_instance:
            raise HTTPException(status_code=503, detail="Mô hình AI (best.pt) chưa được nạp trên Server.")

        raw_bytes = await file.read()
        np_arr = np.frombuffer(raw_bytes, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="File tải lên không phải là ảnh hợp lệ.")

        engine = engine_instance["model"]
        engine.conf_threshold = conf_threshold
        detections = engine.predict(img_bgr, use_sliced_inference=use_sliced_inference)

        summary_by_group = {
            UNIFIED_CLASSES[cid]: {
                "label_vi": UNIFIED_LABELS_VI[cid],
                "count": 0,
                "total_area_percentage": 0.0,
            }
            for cid in UNIFIED_CLASSES
        }
        for det in detections:
            code = det["class_code"]
            summary_by_group[code]["count"] += 1
            summary_by_group[code]["total_area_percentage"] = round(
                summary_by_group[code]["total_area_percentage"] + det["area_percentage"], 3
            )

        response_payload: dict[str, Any] = {
            "filename": file.filename,
            "model_backend": engine.backend,
            "model_file": str(engine.model_path.name),
            "hold_status": "CLEAN_PASSED" if len(detections) == 0 else "DEFECT_DETECTED",
            "total_defects": len(detections),
            "summary_by_group": summary_by_group,
            "detections": detections,
        }

        if return_annotated_image:
            vis_bgr = engine.draw_annotations(img_bgr, detections)
            _, buffer = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            b64_img = base64.b64encode(buffer.tobytes()).decode("utf-8")
            response_payload["annotated_image_base64"] = f"data:image/jpeg;base64,{b64_img}"

        return response_payload

    return app


if __name__ == "__main__":
    print("Pipeline YOLO11m-seg sẵn sàng cho Google Colab (Train & Giữ lại best.pt) và Web/Server (FastAPI).")
    # Quy trình chạy trực tiếp trên Google Colab (Tự động giữ lại best.pt trên Google Drive & tải về máy):
    dirs = download_all_source_datasets(roboflow_api_key="Kd4nwFWOMhiybbfe7SAK", include_kaggle=True)
    yaml_file = merge_and_remap_yolo_datasets(dirs, UNIFIED_DATASET_DIR, convert_boxes_to_polygons=True, apply_clahe_preprocessing=True)
    results, best_pt_path = train_cargo_hold_model(yaml_file, model_weights="yolo11m-seg.pt", epochs=120, imgsz=640, batch_size=16, download_best_pt_when_done=True)
    engine = CargoHoldUnifiedEngine(best_pt_path)  # Chạy suy luận trực tiếp từ file best.pt!