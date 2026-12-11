# -*- coding: utf-8 -*-
"""
Cargo Hold Hybrid 2-Tier Upgrade for YOLO11m-seg
================================================
Companion module for `cargo_hold_yolo_colab_pipeline.py`.

What it adds
------------
1. Hybrid 2-Tier (H2T) class architecture:
   - Tier 1 (coarse, business/action level): contamination, surface_degradation, moisture
   - Tier 2 (fine, model/training level): the original source sub-labels (16 classes)
   - Deterministic class -> family mapping, no custom YOLO head required.
2. Two-tier validation:
   - Tier 1 data audit: taxonomy, YAML/splits, polygon geometry, class coverage,
     duplicate/leakage detection, label audit.
   - Tier 2 model audit: native Ultralytics fine-class mask mAP + a custom
     family-level instance-mask P/R/F1 and cross-family confusion evaluation.
3. Dataset expansion pack:
   - Curated, public Roboflow + Kaggle sources for corrosion, paint, water and
     ship-cabin corrosion.
   - Idempotent downloader with sidecar metadata (`_cargo_hold_source.json`).
   - Manual inbox ingestion for zips/tars (datasets that require login).
   - Mask-pair converter bridge for academic datasets (MaVeCoDD-style).
4. Merger v2:
   - Supports Roboflow YOLO exports, flat `images/ + labels/` Kaggle layouts,
     `classes.txt`, sidecar class names, box -> 4-point polygon conversion.
   - Global perceptual-hash dedupe and optional grouped re-split to stop
     train/val leakage from Roboflow augmentations.
   - Writes `data.yaml`, `cargo_hold_unified_seg.yaml`, merge manifest and
     label audit CSV.

Design notes / assumptions
--------------------------
- Tier 2 keeps the original source sub-labels instead of collapsing them:
  0 surface_rust, 1 paint_peeling, 2 paint_flaking, 3 paint_blistering,
  4 paint_crack, 5 paint_sagging, 6 paint_orange_peel, 7 paint_scratches,
  8 paint_damage, 9 wet_area_water, 10 water_marks, 11 oil_marks,
  12 paint_pinholes, 13 paint_solvent_pop, 14 paint_dust_nibs, 15 paint_fisheye.
- Cargo-residue sub-labels (coal / iron ore / cement) are intentionally absent:
  no downloaded source labels them. Add them as new contiguous IDs when real
  data exists; the `contamination` family already has room for them.
- YOLO11m-seg is trained as a 16-class segmentation model. Tier 1 is a derived
  evaluation/reporting layer. This is deliberate: a custom two-head YOLO would
  be fragile on Colab and would break the existing best.pt.
- "Hybrid" means three concrete things:
  (a) hybrid supervision: fine polygon labels + coarse family labels;
  (b) hybrid validation: deterministic data audit + learned model metrics;
  (c) hybrid evaluation: native fine-class mAP + custom family-level instance F1.
- The module imports the original pipeline lazily. It can be imported without
  ultralytics/roboflow/kagglehub installed; heavy imports happen only in the
  functions that need them.

Quick start (Colab)
-------------------
    import cargo_hold_hybrid_upgrade as h2t
    h2t.print_taxonomy()
    dirs = h2t.download_expansion_pack("/content/raw_datasets_expansion")
    manifest = h2t.merge_sources_v2(dirs, "/content/unified_cargo_hold_seg_dataset")
    report = h2t.HybridValidationRunner(
        weights=None,
        data_yaml="/content/unified_cargo_hold_seg_dataset/cargo_hold_unified_seg.yaml",
    ).run_all()
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import cv2
import numpy as np
import yaml


# ---------------------------------------------------------------------------
# 1. Taxonomy: Tier 1 (family) + Tier 2 (fine class)
# ---------------------------------------------------------------------------

UNIFIED_CLASSES: dict[int, str] = {
    0: "surface_rust",
    1: "paint_peeling",
    2: "paint_flaking",
    3: "paint_blistering",
    4: "paint_crack",
    5: "paint_sagging",
    6: "paint_orange_peel",
    7: "paint_scratches",
    8: "paint_damage",
    9: "wet_area_water",
    10: "water_marks",
    11: "oil_marks",
    12: "paint_pinholes",
    13: "paint_solvent_pop",
    14: "paint_dust_nibs",
    15: "paint_fisheye",
}

UNIFIED_LABELS_VI: dict[int, str] = {
    0: "Gỉ sét bề mặt & gỉ vảy nặng (surface/scale/pack rust)",
    1: "Sơn bong tróc mảng lớn (paint peeling/peel-off)",
    2: "Sơn bong vảy, bột hóa (paint flaking/chalking)",
    3: "Sơn phồng rộp (paint blistering/bubbling)",
    4: "Nứt màng sơn (paint crack)",
    5: "Sơn chảy xệ (paint sagging)",
    6: "Sơn da cam (orange peel)",
    7: "Xước màng sơn (paint scratches)",
    8: "Hư hỏng màng sơn (paint damage/loss)",
    9: "Vùng ướt, vũng nước đọng (water/wet surface)",
    10: "Vệt nước, vết nước (water marks)",
    11: "Vết dầu mỡ (oil marks)",
    12: "Lỗ kim trên màng sơn (pinholes)",
    13: "Bọt dung môi nổ (solvent pop)",
    14: "Hạt bụi, sạn bám màng sơn (dust nibs)",
    15: "Mắt cá, lõm tròn (fisheye/crater)",
}

# Tier 1 = coarse family used for business decisions and family-level validation.
TIER1_FAMILIES: dict[int, str] = {
    0: "contamination",
    1: "surface_degradation",
    2: "moisture",
}

TIER1_LABELS_VI: dict[int, str] = {
    0: "Nhiễm bẩn / cần vệ sinh",
    1: "Suy giảm bề mặt / cần đánh giá sửa chữa",
    2: "Ẩm ướt / cần làm khô & kiểm tra rò rỉ",
}

# The only source of truth for fine -> family mapping.
CLASS_TO_FAMILY: dict[int, int] = {
    0: 1,  # surface_rust -> surface_degradation
    1: 1,  # paint_peeling -> surface_degradation
    2: 1,  # paint_flaking -> surface_degradation
    3: 1,  # paint_blistering -> surface_degradation
    4: 1,  # paint_crack -> surface_degradation
    5: 1,  # paint_sagging -> surface_degradation
    6: 1,  # paint_orange_peel -> surface_degradation
    7: 1,  # paint_scratches -> surface_degradation
    8: 1,  # paint_damage -> surface_degradation
    9: 2,  # wet_area_water -> moisture
    10: 2,  # water_marks -> moisture
    11: 0,  # oil_marks -> contamination
    12: 1,  # paint_pinholes -> surface_degradation
    13: 1,  # paint_solvent_pop -> surface_degradation
    14: 1,  # paint_dust_nibs -> surface_degradation
    15: 1,  # paint_fisheye -> surface_degradation
}

FAMILY_TO_FINE: dict[int, list[int]] = {
    0: [11],
    1: [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15],
    2: [9, 10],
}

# Action semantics used by reporting / hold-readiness helpers.
FAMILY_ACTIONS: dict[str, str] = {
    "contamination": "CLEANING_REQUIRED",
    "surface_degradation": "REPAIR_ASSESSMENT",
    "moisture": "DRYING_AND_LEAK_CHECK",
}

# Extended source-label map. The original map is merged in at runtime when the
# legacy pipeline is importable, but this copy keeps the upgrade standalone.
DEFAULT_SOURCE_TO_UNIFIED_MAP: dict[str, int] = {
    # Cargo residue (coal / iron ore / cement) has no labelled source yet, so
    # it has no fine ID in this build. Those names stay unmapped on purpose.
    # --- 0: surface rust / corrosion ---------------------------------------
    "rust": 0,
    "corrosion": 0,
    "corrosion stain": 0,
    "corrosion stains": 0,
    "rust stain": 0,
    "rust stains": 0,
    "surface corrosion": 0,
    "scaling": 0,
    "korosi": 0,
    "corrosao": 0,
    "corrosão": 0,
    "rusty": 0,
    "corroded": 0,
    "heavy corrosion": 0,
    "light corrosion": 0,
    "moderate corrosion": 0,
    "high corrosion": 0,
    "medium corrosion": 0,
    "low corrosion": 0,
    "corrosion area": 0,
    "corrosion damage": 0,
    "corrosion pitting": 0,
    "pitting": 0,
    "steel corrosion": 0,
    "fair steel corrosion": 0,
    "poor steel corrosion": 0,
    "severe steel corrosion": 0,
    "rust 06 11": 0,
    "cbc": 0,
    "fair": 0,
    "poor": 0,
    "severe": 0,
    # --- 1: paint peeling --------------------------------------------------
    "peel off": 1,
    "paint peeling": 1,
    "paint peel": 1,
    "paint peel off": 1,
    "peeling paint": 1,
    "peeling": 1,
    "peeling paint defect": 1,
    "peel": 1,
    "delamination": 1,
    "detachment": 1,
    "paint peeling blistering": 1,  # legacy 5-class alias
    # --- 2: paint flaking --------------------------------------------------
    "flaking": 2,
    "flaking plaster": 2,
    "flake": 2,
    "flakes": 2,
    "spalling": 2,
    "spall": 2,
    "chalking": 2,
    # --- 3: paint blistering ----------------------------------------------
    "blistering": 3,
    "blister": 3,
    "blisters": 3,
    "bubble": 3,
    "bubbles": 3,
    "bubbling": 3,
    # --- 4: paint crack ----------------------------------------------------
    "crack": 4,
    "cracks": 4,
    "cracking": 4,
    "complex crack": 4,
    # --- 5: paint sagging --------------------------------------------------
    "paint sagging": 5,
    "sagging": 5,
    "sag": 5,
    "paint sagging or paint run": 5,
    "paint run": 5,
    "paint runs": 5,
    "slippage": 5,
    # --- 6: orange peel ----------------------------------------------------
    "orange peel": 6,
    "orange peel defect": 6,
    "orangepeel": 6,
    "wrinkle": 6,
    # --- 7: paint scratches ------------------------------------------------
    "scratch": 7,
    "scratches": 7,
    "scuff": 7,
    "scuffs": 7,
    "abrasion marks": 7,
    "abrasion": 7,
    # --- 8: paint damage / coating loss ------------------------------------
    "paint damage": 8,
    "paint loss": 8,
    "coating damage": 8,
    "coating defect": 8,
    "unpainted": 8,
    "patchy paint coverage": 8,
    # --- 9: wet area / standing water --------------------------------------
    "water": 9,
    "wet surface": 9,
    "wet area": 9,
    "puddle": 9,
    "water puddle": 9,
    "water puddles": 9,
    "flaque d'eau": 9,
    "flaque": 9,
    "water seepage": 9,
    "0 water seepage": 9,
    "seepage": 9,
    "leakage": 9,
    "leak": 9,
    "water leakage": 9,
    "water leak": 9,
    "water leaking": 9,
    "water ingress": 9,
    "water accumulation": 9,
    "standing water": 9,
    "dampness": 9,
    "damp": 9,
    "wet": 9,
    "water damage": 9,
    # --- 10: water marks / water stains ------------------------------------
    "water marks": 10,
    "water mark": 10,
    "water stain": 10,
    "water stains": 10,
    "water spot": 10,
    "water spots": 10,
    # --- 11: oil marks / oil stains ----------------------------------------
    "oil marks": 11,
    "oil mark": 11,
    "oil stain": 11,
    "oil stains": 11,
    "oil spot": 11,
    "oil spots": 11,
    # --- 12: pinholes ------------------------------------------------------
    "pinholes": 12,
    "pinhole": 12,
    "pin holes": 12,
    "pin hole": 12,
    # --- 13: solvent pop ---------------------------------------------------
    "solventpop": 13,
    "solvent pop": 13,
    "solvent popping": 13,
    # --- 14: dust / nibs ---------------------------------------------------
    "dust": 14,
    "dust nibs": 14,
    "nibs": 14,
    "foreign matter": 14,
    # --- 15: fisheye / craters ---------------------------------------------
    "fisheye": 15,
    "fish eye": 15,
    "crater": 15,
    "craters": 15,
}

# Classes that are deliberately ignored (not part of the fine-class contract).
IGNORED_SOURCE_CLASSES: set[str] = {
    "background",
    "bolts",
    "stickers",
    "mold",
    "mould",
    "algae",
    "biofouling",
    "structure damage",
    "dent",
    "hole",
    "normal",
    "good",
    "defects",
    "marine growth",
    "sea chest gratings",
    "overboard valves",
    "propeller",
    "anodes",
    "bilge keel",
    "ship hull",
    # Non-defect / non-target labels from the rare-class supplements.
    "boiler tank",
    "roi",
    "region",
    "string",
    "strings",
    "fingerprint",
    "fibre",
    "bump",
    "bulge",
    "buldge",
    "lump",
    "more dft",
    "high dft",
    "painting defect",
    "oil stain grasim polygon",
    "cold cracks",
    "edge curvature",
    "dent marks",
    "fold marks",
    "crease",
    "waviness",
    "severity waviness",
}


def normalize_class_name(name: Any) -> str:
    """Lowercase, strip punctuation, and collapse separators for stable lookup."""
    text = str(name).strip().lower()
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


SOURCE_TO_UNIFIED_MAP: dict[str, int] = {
    normalize_class_name(key): int(value)
    for key, value in DEFAULT_SOURCE_TO_UNIFIED_MAP.items()
}
# Identity mapping for the 5 canonical names, so a source that already exports
# `surface_rust` / `paint_peeling` etc. always round-trips.
for _class_id, _class_name in UNIFIED_CLASSES.items():
    SOURCE_TO_UNIFIED_MAP.setdefault(normalize_class_name(_class_name), _class_id)


def get_source_to_unified_map(extra: dict[str, int] | None = None) -> dict[str, int]:
    """Return the effective mapping, optionally merged with the legacy pipeline."""
    mapping = dict(SOURCE_TO_UNIFIED_MAP)
    legacy = get_legacy_pipeline(required=False)
    if legacy is not None:
        for key, value in getattr(legacy, "SOURCE_TO_UNIFIED_MAP", {}).items():
            mapping.setdefault(normalize_class_name(key), int(value))
    if extra:
        for key, value in extra.items():
            mapping[normalize_class_name(key)] = int(value)
    return mapping


def get_legacy_pipeline(required: bool = True):
    """Import the original pipeline lazily.

    Returns None when not required; raises a helpful error when required.
    """
    try:
        import cargo_hold_yolo_colab_pipeline as legacy  # type: ignore

        return legacy
    except Exception as exc:  # pragma: no cover - depends on Colab environment
        if not required:
            return None
        raise ImportError(
            "Không import được `cargo_hold_yolo_colab_pipeline.py`.\n"
            "Trên Colab: upload file gốc vào /content (hoặc thêm thư mục chứa file "
            "vào sys.path) rồi chạy lại cell.\n"
            f"Chi tiết lỗi: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# 2. Small utilities
# ---------------------------------------------------------------------------


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def write_yaml(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)


def stable_hash(text: str, seed: int = 42) -> int:
    digest = hashlib.md5(f"{seed}:{text}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


def safe_name(text: str) -> str:
    text = re.sub(r"[^\w.\-]+", "_", str(text), flags=re.UNICODE)
    return text.strip("._") or "source"


def imread_any(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """``cv2.imread`` that survives non-ASCII paths on Windows.

    OpenCV opens files with the ANSI codepage, so a project folder named
    ``Tài liệu`` makes every absolute-path read return None. Reading the bytes
    and decoding them avoids the narrow-path call entirely.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_any(path: str | Path, image: np.ndarray, ext: str | None = None) -> bool:
    """``cv2.imwrite`` counterpart of :func:`imread_any`."""
    path = Path(path)
    suffix = ext or path.suffix or ".png"
    ok, buffer = cv2.imencode(suffix, image)
    if not ok:
        return False
    try:
        buffer.tofile(str(path))
    except OSError:
        return False
    return True


def dhash_image(path: str | Path, hash_size: int = 8) -> str | None:
    """64-bit difference hash. Returns 16 hex chars, or None for unreadable image."""
    img = imread_any(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = img[:, 1:] > img[:, :-1]
    return np.packbits(diff.flatten()).tobytes().hex()


def hamming_hex(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


AUG_PREFIX_RE = re.compile(
    r"^(?:orig|blur|bright|dark|rotated|rotate|flip|noise|crop|aug)[_-]",
    re.IGNORECASE,
)


def base_stem(stem: str) -> str:
    """Group Roboflow augmentation variants and collision suffixes.

    Besides the ``.rf.<hash>`` suffix, some exports prefix the same source
    image with an augmentation name (``orig_``/``blur_``/``bright_``/
    ``rotated_``). Stripping that prefix keeps every variant in one split,
    which is what stops augmented copies from leaking into valid/test.
    """
    value = re.sub(r"\.rf\.[0-9a-fA-F]+$", "", stem)
    value = AUG_PREFIX_RE.sub("", value)
    value = re.sub(r"__\d+$", "", value)
    return value.lower()


def parse_yolo_line(line: str) -> tuple[int, list[float]] | None:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        class_id = int(float(parts[0]))
        coords = [float(value) for value in parts[1:]]
    except (TypeError, ValueError):
        return None
    return class_id, coords


def polygon_area(coords: Sequence[float]) -> float:
    """Absolute area of a normalized polygon (shoelace)."""
    if len(coords) < 6 or len(coords) % 2 != 0:
        return 0.0
    points = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    x = points[:, 0]
    y = points[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5)


def clamp_polygon(coords: Sequence[float]) -> list[float]:
    return [float(min(1.0, max(0.0, value))) for value in coords]


def bbox_xywh_to_polygon(cx: float, cy: float, bw: float, bh: float) -> list[float]:
    x1 = float(np.clip(cx - bw / 2.0, 0.0, 1.0))
    y1 = float(np.clip(cy - bh / 2.0, 0.0, 1.0))
    x2 = float(np.clip(cx + bw / 2.0, 0.0, 1.0))
    y2 = float(np.clip(cy + bh / 2.0, 0.0, 1.0))
    return [x1, y1, x2, y1, x2, y2, x1, y2]


def apply_clahe_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """Local contrast enhancement; same recipe as the legacy pipeline."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    merged = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def find_image_for_stem(image_dir: Path, stem: str) -> Path | None:
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    exact = [p for p in image_dir.glob(f"{stem}.*") if p.suffix.lower() in suffixes]
    if exact:
        return sorted(exact)[0]
    # Case-insensitive fallback for datasets exported from Windows.
    target = stem.lower()
    for path in image_dir.iterdir():
        if path.is_file() and path.suffix.lower() in suffixes and path.stem.lower() == target:
            return path
    return None


def class_names_from_yaml(data_cfg: dict[str, Any]) -> list[str]:
    names = data_cfg.get("names")
    if isinstance(names, dict):
        def sort_key(key: Any) -> tuple[int, str]:
            try:
                return int(key), ""
            except (TypeError, ValueError):
                return 10**9, str(key)

        return [str(names[key]) for key in sorted(names, key=sort_key)]
    if isinstance(names, list):
        return [str(name) for name in names]
    return []


def class_names_from_classes_txt(root: Path) -> list[str]:
    candidates = [
        root / "classes.txt",
        root / "obj.names",
        root / "labels" / "classes.txt",
        root / "_darknet.labels",
    ]
    for path in candidates:
        if path.is_file():
            lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()]
            lines = [line for line in lines if line]
            if lines:
                return lines
    for path in root.rglob("classes.txt"):
        lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()]
        lines = [line for line in lines if line]
        if lines:
            return lines
    return []


def find_dataset_yaml(dataset_dir: str | Path) -> Path:
    dataset_dir = Path(dataset_dir)
    for name in ("cargo_hold_unified_seg.yaml", "data.yaml", "dataset.yaml"):
        candidate = dataset_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Không tìm thấy data.yaml/cargo_hold_unified_seg.yaml trong: {dataset_dir}"
    )


def resolve_split_from_value(root: Path, value: Any) -> tuple[Path, Path] | None:
    """Resolve a YAML `train`/`val` value to (images_dir, labels_dir)."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if not value:
        return None
    path = Path(str(value))
    if not path.is_absolute():
        path = root / path
    if not path.exists() or path.is_file():
        return None
    if path.name.lower() == "images":
        labels = path.parent / "labels"
        if labels.is_dir():
            return path, labels
    if (path / "images").is_dir():
        labels = path / "labels"
        if labels.is_dir():
            return path / "images", labels
    return None


def resolve_dataset_splits(
    dataset_dir: str | Path,
    data_cfg: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, tuple[Path, Path]], list[str]]:
    """Return (dataset_root, {split: (images, labels)}, class_names)."""
    dataset_dir = Path(dataset_dir)
    if data_cfg is None:
        data_cfg = read_yaml(find_dataset_yaml(dataset_dir))

    root_value = data_cfg.get("path", str(dataset_dir))
    root = Path(str(root_value))
    if not root.is_absolute():
        root = (dataset_dir / root).resolve()

    names = class_names_from_yaml(data_cfg)
    if not names:
        names = class_names_from_classes_txt(dataset_dir)
    if not names:
        names = [UNIFIED_CLASSES[index] for index in sorted(UNIFIED_CLASSES)]

    splits: dict[str, tuple[Path, Path]] = {}
    aliases = {
        "train": ("train", "training"),
        "valid": ("val", "valid", "validation"),
        "test": ("test", "testing"),
    }
    for split, keys in aliases.items():
        resolved = None
        for key in keys:
            resolved = resolve_split_from_value(root, data_cfg.get(key))
            if resolved:
                break
        if resolved:
            splits[split] = resolved

    standard = {
        "train": ("train/images", "training/images", "images/train"),
        "valid": ("valid/images", "val/images", "validation/images", "images/valid", "images/val"),
        "test": ("test/images", "testing/images", "images/test"),
    }
    for split, relatives in standard.items():
        if split in splits:
            continue
        for relative in relatives:
            images = root / relative
            if not images.is_dir():
                continue
            if relative.startswith("images/"):
                labels = root / "labels" / relative.split("/", 1)[1]
            else:
                labels = images.parent / "labels"
            if labels.is_dir():
                splits[split] = (images, labels)
                break

    if not splits:
        flat = find_flat_dirs(root)
        if flat:
            splits["train"] = flat

    unique_splits: dict[str, tuple[Path, Path]] = {}
    seen_dirs: set[tuple[Path, Path]] = set()
    for split, (images, labels) in splits.items():
        key = (images.resolve(), labels.resolve())
        if key in seen_dirs:
            continue
        seen_dirs.add(key)
        unique_splits[split] = (images, labels)
    return root, unique_splits, names


def find_flat_dirs(root: Path) -> tuple[Path, Path] | None:
    """Find a flat `images/ + labels/` pair, including nested Kaggle layouts."""
    for images in sorted(root.rglob("images")):
        if not images.is_dir():
            continue
        labels = images.parent / "labels"
        if labels.is_dir():
            return images, labels
    return None


# ---------------------------------------------------------------------------
# 3. Taxonomy validation (Tier 1 contract)
# ---------------------------------------------------------------------------


@dataclass
class ValidationIssue:
    severity: str  # "error" | "warning" | "info"
    code: str
    message: str
    path: str | None = None
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }
        if self.path:
            payload["path"] = self.path
        if self.context:
            payload["context"] = self.context
        return payload


class HybridTaxonomy:
    """Validate and expose the two-tier class contract.

    Tier 1 is a partition of Tier 2. Every fine class must map to exactly one
    family, and every family must contain at least one fine class.
    """

    def __init__(
        self,
        classes: dict[int, str] | None = None,
        families: dict[int, str] | None = None,
        class_to_family: dict[int, int] | None = None,
    ) -> None:
        self.classes = dict(classes or UNIFIED_CLASSES)
        self.families = dict(families or TIER1_FAMILIES)
        self.class_to_family = dict(class_to_family or CLASS_TO_FAMILY)

    def family_of(self, fine_id: int) -> int:
        return self.class_to_family[fine_id]

    def family_name_of(self, fine_id: int) -> str:
        return self.families[self.class_to_family[fine_id]]

    def fine_ids_of(self, family_id: int) -> list[int]:
        return [fine_id for fine_id, fam in self.class_to_family.items() if fam == family_id]

    def validate(self) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        if not self.classes:
            issues.append(ValidationIssue("error", "taxonomy.empty", "Không có lớp Tier 2 nào."))
        if not self.families:
            issues.append(ValidationIssue("error", "taxonomy.no_families", "Không có family Tier 1 nào."))

        fine_ids = sorted(self.classes)
        if fine_ids and fine_ids != list(range(len(fine_ids))):
            issues.append(
                ValidationIssue(
                    "error",
                    "taxonomy.non_contiguous_fine_ids",
                    f"Tier 2 class IDs phải liên tục từ 0; hiện tại: {fine_ids}",
                )
            )
        family_ids = sorted(self.families)
        if family_ids and family_ids != list(range(len(family_ids))):
            issues.append(
                ValidationIssue(
                    "error",
                    "taxonomy.non_contiguous_family_ids",
                    f"Tier 1 family IDs phải liên tục từ 0; hiện tại: {family_ids}",
                )
            )

        normalized_fine = [normalize_class_name(name) for name in self.classes.values()]
        if len(normalized_fine) != len(set(normalized_fine)):
            issues.append(
                ValidationIssue("error", "taxonomy.duplicate_fine_names", "Tên Tier 2 bị trùng sau chuẩn hóa.")
            )
        normalized_family = [normalize_class_name(name) for name in self.families.values()]
        if len(normalized_family) != len(set(normalized_family)):
            issues.append(
                ValidationIssue("error", "taxonomy.duplicate_family_names", "Tên Tier 1 bị trùng sau chuẩn hóa.")
            )

        for fine_id, fine_name in self.classes.items():
            family_id = self.class_to_family.get(fine_id)
            if family_id is None:
                issues.append(
                    ValidationIssue(
                        "error",
                        "taxonomy.unmapped_fine_class",
                        f"Lớp Tier 2 {fine_id} ({fine_name}) chưa được map vào Tier 1.",
                    )
                )
            elif family_id not in self.families:
                issues.append(
                    ValidationIssue(
                        "error",
                        "taxonomy.unknown_family",
                        f"Lớp {fine_name} map vào family {family_id} không tồn tại.",
                    )
                )

        for family_id, family_name in self.families.items():
            if not self.fine_ids_of(family_id):
                issues.append(
                    ValidationIssue(
                        "error",
                        "taxonomy.empty_family",
                        f"Family Tier 1 {family_id} ({family_name}) không có lớp Tier 2 nào.",
                    )
                )

        extra = set(self.class_to_family) - set(self.classes)
        if extra:
            issues.append(
                ValidationIssue(
                    "warning",
                    "taxonomy.extra_mappings",
                    f"Có mapping cho class ID không tồn tại: {sorted(extra)}",
                )
            )
        return issues

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier1_families": {str(key): value for key, value in self.families.items()},
            "tier1_labels_vi": {str(key): value for key, value in TIER1_LABELS_VI.items()},
            "tier2_classes": {str(key): value for key, value in self.classes.items()},
            "tier2_labels_vi": {str(key): value for key, value in UNIFIED_LABELS_VI.items()},
            "class_to_family": {str(key): value for key, value in self.class_to_family.items()},
            "family_to_fine": {
                str(key): value for key, value in self._family_to_fine().items()
            },
            "actions": FAMILY_ACTIONS,
        }

    def _family_to_fine(self) -> dict[int, list[int]]:
        return {family_id: self.fine_ids_of(family_id) for family_id in self.families}

    def to_markdown(self) -> str:
        lines = [
            "| Tier 1 (family) | Tier 2 (fine class) | ID | Hành động gợi ý |",
            "|---|---|---|---|",
        ]
        for family_id, family_name in self.families.items():
            for fine_id in self.fine_ids_of(family_id):
                lines.append(
                    f"| {family_name} | {self.classes[fine_id]} | {fine_id} | "
                    f"{FAMILY_ACTIONS.get(family_name, 'REVIEW')} |"
                )
        return "\n".join(lines)


def print_taxonomy() -> None:
    print(HybridTaxonomy().to_markdown())


# ---------------------------------------------------------------------------
# 4. Source discovery, sidecar metadata, and layout resolution
# ---------------------------------------------------------------------------

SIDECAR_NAME = "_cargo_hold_source.json"


@dataclass
class SourceSpec:
    path: Path
    name: str
    class_names: list[str] | None = None
    role: str = "train"  # train | background | eval
    domain: str = "generic"  # marine | industrial | building | bridge | generic
    license: str = "unknown"
    source_url: str = ""
    max_images: int | None = None
    split: str | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "name": self.name,
            "class_names": self.class_names,
            "role": self.role,
            "domain": self.domain,
            "license": self.license,
            "source_url": self.source_url,
            "max_images": self.max_images,
            "split": self.split,
            "note": self.note,
        }


@dataclass
class SourceLayout:
    root: Path
    class_names: list[str]
    splits: dict[str, tuple[Path, Path]]
    flat: bool
    sidecar: dict[str, Any]


def read_source_sidecar(root: str | Path) -> dict[str, Any]:
    path = Path(root) / SIDECAR_NAME
    if not path.is_file():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_source_sidecar(root: str | Path, payload: dict[str, Any]) -> Path:
    path = Path(root) / SIDECAR_NAME
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return path


def resolve_source_layout(spec: SourceSpec) -> SourceLayout:
    """Resolve class names and split directories for one source.

    Supported layouts:
      - standard YOLO: train/images + train/labels, valid|val, test
      - Roboflow export (standard layout, data.yaml)
      - flat Kaggle: images/ + labels/ (nested allowed)
      - images/train + labels/train
      - classes.txt / obj.names / sidecar class names
    """
    root = Path(spec.path)
    if not root.exists():
        raise FileNotFoundError(f"Source không tồn tại: {root}")

    sidecar = read_source_sidecar(root)
    data_cfg: dict[str, Any] = {}
    yaml_candidates = [
        root / "cargo_hold_unified_seg.yaml",
        root / "data.yaml",
        root / "dataset.yaml",
    ]
    yaml_candidates += list(root.rglob("data.yaml"))[:3]
    for yaml_path in yaml_candidates:
        if yaml_path.is_file():
            data_cfg = read_yaml(yaml_path)
            root = yaml_path.parent
            break

    names = list(spec.class_names or [])
    if not names:
        names = class_names_from_yaml(data_cfg)
    if not names:
        names = [str(name) for name in sidecar.get("class_names", []) if str(name).strip()]
    if not names:
        names = class_names_from_classes_txt(root)
    if not names and spec.role == "background":
        # A clean-hold negative folder may contain only images + empty labels.
        names = list(UNIFIED_CLASSES.values())
    if not names:
        raise ValueError(
            f"Không xác định được tên lớp cho source {root}. "
            "Hãy thêm data.yaml/classes.txt hoặc truyền SourceSpec.class_names."
        )

    splits: dict[str, tuple[Path, Path]] = {}
    aliases = {
        "train": ("train", "training"),
        "valid": ("val", "valid", "validation"),
        "test": ("test", "testing"),
    }
    for split, keys in aliases.items():
        for key in keys:
            resolved = resolve_split_from_value(root, data_cfg.get(key))
            if resolved:
                splits[split] = resolved
                break

    standard = {
        "train": ("train/images", "training/images", "images/train"),
        "valid": ("valid/images", "val/images", "validation/images", "images/valid", "images/val"),
        "test": ("test/images", "testing/images", "images/test"),
    }
    for split, relatives in standard.items():
        if split in splits:
            continue
        for relative in relatives:
            images = root / relative
            if not images.is_dir():
                continue
            if relative.startswith("images/"):
                labels = root / "labels" / relative.split("/", 1)[1]
            else:
                labels = images.parent / "labels"
            if labels.is_dir():
                splits[split] = (images, labels)
                break

    flat = False
    if not splits:
        flat_dirs = find_flat_dirs(root)
        if flat_dirs:
            splits["train"] = flat_dirs
            flat = True

    # Some converters (including the legacy mask-pair bridge) set val=train.
    # Keep one split per physical directory instead of merging every image twice.
    unique_splits: dict[str, tuple[Path, Path]] = {}
    seen_dirs: set[tuple[Path, Path]] = set()
    for split, (images, labels) in splits.items():
        key = (images.resolve(), labels.resolve())
        if key in seen_dirs:
            continue
        seen_dirs.add(key)
        unique_splits[split] = (images, labels)
    splits = unique_splits

    if not splits:
        raise ValueError(
            f"Không tìm thấy cấu trúc ảnh/nhãn YOLO trong {root}. "
            "Cần train/images + train/labels, valid/images + valid/labels, "
            "hoặc images/ + labels/."
        )

    return SourceLayout(
        root=root,
        class_names=names,
        splits=splits,
        flat=flat,
        sidecar=sidecar,
    )


def canonical_split(name: str) -> str:
    value = name.strip().lower()
    if value in {"train", "training"}:
        return "train"
    if value in {"valid", "val", "validation"}:
        return "valid"
    if value in {"test", "testing"}:
        return "test"
    return "train"


# ---------------------------------------------------------------------------
# 5. Label remapping and merger v2
# ---------------------------------------------------------------------------


@dataclass
class RemapStats:
    kept_lines: int = 0
    skipped_invalid: int = 0
    skipped_unmapped: int = 0
    skipped_small: int = 0
    unmapped_classes: Counter = field(default_factory=Counter)
    class_instances: Counter = field(default_factory=Counter)
    source_class_instances: Counter = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kept_lines": self.kept_lines,
            "skipped_invalid": self.skipped_invalid,
            "skipped_unmapped": self.skipped_unmapped,
            "skipped_small": self.skipped_small,
            "unmapped_classes": dict(self.unmapped_classes),
            "class_instances": {str(key): value for key, value in self.class_instances.items()},
            "source_class_instances": dict(self.source_class_instances),
        }


def remap_label_lines(
    lines: Iterable[str],
    source_names: Sequence[str],
    class_map: dict[str, int],
    *,
    convert_boxes_to_polygons: bool = True,
    min_polygon_area: float = 1e-7,
) -> tuple[list[str], RemapStats]:
    """Remap source YOLO lines to the fine-class YOLO-seg contract."""
    stats = RemapStats()
    output: list[str] = []

    for raw_line in lines:
        parsed = parse_yolo_line(raw_line)
        if parsed is None:
            stats.skipped_invalid += 1
            continue
        source_id, coords = parsed

        if source_id < 0 or source_id >= len(source_names):
            stats.skipped_invalid += 1
            continue
        source_name = source_names[source_id]
        normalized = normalize_class_name(source_name)
        unified_id = class_map.get(normalized)
        if unified_id is None:
            if normalized in IGNORED_SOURCE_CLASSES:
                stats.skipped_unmapped += 1
            else:
                stats.skipped_unmapped += 1
                stats.unmapped_classes[source_name] += 1
            continue

        if len(coords) == 4:
            if not convert_boxes_to_polygons:
                stats.skipped_invalid += 1
                continue
            cx, cy, bw, bh = coords
            if bw <= 0.0 or bh <= 0.0:
                stats.skipped_invalid += 1
                continue
            coords = bbox_xywh_to_polygon(cx, cy, bw, bh)
        elif len(coords) < 6 or len(coords) % 2 != 0:
            stats.skipped_invalid += 1
            continue

        coords = clamp_polygon(coords)
        if polygon_area(coords) < min_polygon_area:
            stats.skipped_small += 1
            continue

        formatted = " ".join(f"{value:.6f}" for value in coords)
        output.append(f"{unified_id} {formatted}\n")
        stats.kept_lines += 1
        stats.class_instances[int(unified_id)] += 1
        stats.source_class_instances[source_name] += 1

    return output, stats


def _unique_stem(output_images: Path, output_labels: Path, desired: str, suffix: str) -> str:
    """Pick a stem unique across *all* splits.

    `regroup_splits` moves files between splits later; uniqueness only inside the
    current split would let two files collide after regrouping.
    """
    root = output_images.parent.parent
    candidate = desired
    counter = 1

    def taken(stem: str) -> bool:
        for split in ("train", "valid", "test"):
            split_root = root / split
            if (split_root / "images" / f"{stem}{suffix}").exists():
                return True
            if (split_root / "labels" / f"{stem}.txt").exists():
                return True
        return False

    while taken(candidate):
        candidate = f"{desired}__{counter}"
        counter += 1
    return candidate


def merge_sources_v2(
    sources: Sequence[SourceSpec | str | Path],
    output_dir: str | Path,
    *,
    convert_boxes_to_polygons: bool = True,
    apply_clahe: bool = False,
    dedupe: bool = True,
    max_images_per_source: int | None = 4000,
    val_ratio_for_flat: float = 0.15,
    regroup: str | None = None,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
    min_polygon_area: float = 1e-7,
    verbose: bool = True,
) -> dict[str, Any]:
    """Merge heterogeneous YOLO sources into the fine-class segmentation dataset.

    This is intentionally a new function instead of patching the legacy merger:
    it adds sidecar class names, flat-layout support, global dedupe, grouped
    re-split and a machine-readable manifest, while keeping the same output
    contract (`train/images`, `valid/images`, `test/images`, data.yaml).
    """
    output_dir = ensure_dir(output_dir)
    for split in ("train", "valid", "test"):
        ensure_dir(output_dir / split / "images")
        ensure_dir(output_dir / split / "labels")

    class_map = get_source_to_unified_map()
    specs: list[SourceSpec] = []
    for item in sources:
        if isinstance(item, SourceSpec):
            specs.append(item)
        else:
            path = Path(item)
            specs.append(SourceSpec(path=path, name=safe_name(path.name)))

    totals = {
        "images_seen": 0,
        "images_written": 0,
        "instances_written": 0,
        "skipped_duplicate": 0,
        "skipped_empty": 0,
        "skipped_no_image": 0,
        "skipped_invalid": 0,
        "skipped_unmapped": 0,
        "per_class": {str(key): 0 for key in UNIFIED_CLASSES},
    }
    source_reports: list[dict[str, Any]] = []
    label_audit: Counter = Counter()
    seen_hashes: dict[str, str] = {}

    for spec in specs:
        try:
            layout = resolve_source_layout(spec)
        except Exception as exc:
            if verbose:
                print(f"[!] Bỏ qua source {spec.name}: {exc}")
            source_reports.append({**spec.to_dict(), "error": str(exc)})
            continue

        source_stats = {
            "images_seen": 0,
            "images_written": 0,
            "instances_written": 0,
            "skipped_duplicate": 0,
            "skipped_empty": 0,
            "skipped_no_image": 0,
            "skipped_invalid": 0,
            "skipped_unmapped": 0,
            "unmapped_classes": Counter(),
            "class_instances": Counter(),
            "splits": Counter(),
        }
        max_images = spec.max_images if spec.max_images is not None else max_images_per_source
        reached_limit = False

        if verbose:
            print(f"[*] Merge {spec.name} ({layout.root}) | role={spec.role} | classes={len(layout.class_names)}")

        for split_name, (image_dir, label_dir) in layout.splits.items():
            if reached_limit:
                break
            for label_path in sorted(label_dir.glob("*.txt")):
                if reached_limit:
                    break
                source_stats["images_seen"] += 1
                totals["images_seen"] += 1

                image_path = find_image_for_stem(image_dir, label_path.stem)
                if image_path is None:
                    source_stats["skipped_no_image"] += 1
                    continue

                if spec.role == "background":
                    output_lines: list[str] = []
                    remap = RemapStats()
                else:
                    raw_lines = label_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                    output_lines, remap = remap_label_lines(
                        raw_lines,
                        layout.class_names,
                        class_map,
                        convert_boxes_to_polygons=convert_boxes_to_polygons,
                        min_polygon_area=min_polygon_area,
                    )
                    source_stats["skipped_invalid"] += remap.skipped_invalid
                    source_stats["skipped_unmapped"] += remap.skipped_unmapped
                    totals["skipped_invalid"] += remap.skipped_invalid
                    totals["skipped_unmapped"] += remap.skipped_unmapped
                    source_stats["unmapped_classes"].update(remap.unmapped_classes)
                    for source_name, count in remap.unmapped_classes.items():
                        label_audit[(spec.name, source_name, "unmapped")] += count

                if not output_lines and spec.role != "background":
                    source_stats["skipped_empty"] += 1
                    totals["skipped_empty"] += 1
                    continue

                image_hash = dhash_image(image_path) if dedupe else None
                if dedupe and image_hash is not None and image_hash in seen_hashes:
                    source_stats["skipped_duplicate"] += 1
                    totals["skipped_duplicate"] += 1
                    continue
                if dedupe and image_hash is not None:
                    seen_hashes[image_hash] = str(image_path)

                if spec.split:
                    target_split = canonical_split(spec.split)
                elif spec.role == "eval":
                    target_split = "valid"
                elif layout.flat:
                    bucket = stable_hash(label_path.stem, seed) % 10000
                    target_split = "valid" if bucket < int(val_ratio_for_flat * 10000) else "train"
                else:
                    target_split = canonical_split(split_name)

                output_images = output_dir / target_split / "images"
                output_labels = output_dir / target_split / "labels"
                desired = f"{safe_name(spec.name)}_{image_path.stem}"
                out_stem = _unique_stem(output_images, output_labels, desired, image_path.suffix.lower())
                out_image = output_images / f"{out_stem}{image_path.suffix.lower()}"
                out_label = output_labels / f"{out_stem}.txt"

                if apply_clahe:
                    image_bgr = imread_any(image_path)
                    if image_bgr is None:
                        source_stats["skipped_no_image"] += 1
                        continue
                    if not imwrite_any(out_image, apply_clahe_bgr(image_bgr)):
                        source_stats["skipped_no_image"] += 1
                        continue
                else:
                    shutil.copy2(image_path, out_image)

                out_label.write_text("".join(output_lines), encoding="utf-8")

                source_stats["images_written"] += 1
                source_stats["instances_written"] += len(output_lines)
                source_stats["splits"][target_split] += 1
                totals["images_written"] += 1
                totals["instances_written"] += len(output_lines)
                for line in output_lines:
                    class_id = int(line.split(" ", 1)[0])
                    totals["per_class"][str(class_id)] += 1
                    source_stats["class_instances"][class_id] += 1
                for source_name, count in remap.source_class_instances.items():
                    label_audit[(spec.name, source_name, "mapped")] += count

                if max_images is not None and source_stats["images_written"] >= max_images:
                    reached_limit = True
                    break

        source_report = {**spec.to_dict(), "resolved_root": str(layout.root)}
        source_report.update(
            {
                "images_seen": source_stats["images_seen"],
                "images_written": source_stats["images_written"],
                "instances_written": source_stats["instances_written"],
                "skipped_duplicate": source_stats["skipped_duplicate"],
                "skipped_empty": source_stats["skipped_empty"],
                "skipped_no_image": source_stats["skipped_no_image"],
                "skipped_invalid": source_stats["skipped_invalid"],
                "skipped_unmapped": source_stats["skipped_unmapped"],
                "unmapped_classes": dict(source_stats["unmapped_classes"]),
                "class_instances": {str(key): value for key, value in source_stats["class_instances"].items()},
                "splits": dict(source_stats["splits"]),
            }
        )
        source_reports.append(source_report)
        if verbose:
            print(
                f"    -> {source_stats['images_written']} ảnh, "
                f"{source_stats['instances_written']} instances, "
                f"bỏ trùng {source_stats['skipped_duplicate']}, "
                f"bỏ rỗng {source_stats['skipped_empty']}"
            )

    yaml_cfg = {
        "path": str(output_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": UNIFIED_CLASSES,
    }
    write_yaml(output_dir / "cargo_hold_unified_seg.yaml", yaml_cfg)
    write_yaml(output_dir / "data.yaml", yaml_cfg)
    write_yaml(output_dir / "tier1_taxonomy.yaml", HybridTaxonomy().to_dict())

    manifest: dict[str, Any] = {
        "schema_version": "2.0",
        "generated_at": now_iso(),
        "output_dir": str(output_dir.resolve()),
        "taxonomy": HybridTaxonomy().to_dict(),
        "sources": source_reports,
        "totals": totals,
        "dedupe_enabled": bool(dedupe),
        "unique_hashes": len(seen_hashes),
        "regroup": regroup,
    }

    if regroup == "grouped":
        split_report = regroup_splits(
            output_dir,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            verbose=verbose,
        )
        manifest["grouped_split"] = split_report

    with open(output_dir / "_cargo_hold_merge_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    with open(output_dir / "label_audit.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "source_class", "status", "instances"])
        for (source, source_class, status), count in sorted(label_audit.items()):
            writer.writerow([source, source_class, status, count])

    if verbose:
        print("\n[+] MERGE HOÀN TẤT")
        for split in ("train", "valid", "test"):
            count = len(list((output_dir / split / "images").glob("*.*")))
            print(f"    {split:5s}: {count} ảnh")
        for class_id, count in totals["per_class"].items():
            print(f"    class {class_id} ({UNIFIED_CLASSES[int(class_id)]}): {count} instances")
    return manifest


def regroup_splits(
    dataset_dir: str | Path,
    *,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Re-split by base image group so augmented variants cannot leak.

    Roboflow exports often put `image_jpg.rf.<hash>.jpg` variants of the same
    source image into different splits. Grouping by the stem before `.rf.` and
    assigning the whole group to one split removes that leakage.
    """
    dataset_dir = Path(dataset_dir)
    records: list[tuple[str, Path, Path]] = []
    for split in ("train", "valid", "test"):
        image_dir = dataset_dir / split / "images"
        label_dir = dataset_dir / split / "labels"
        if not image_dir.is_dir():
            continue
        for image_path in sorted(image_dir.glob("*.*")):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            records.append((split, image_path, label_path))

    groups: dict[str, list[tuple[str, Path, Path]]] = defaultdict(list)
    for split, image_path, label_path in records:
        groups[base_stem(image_path.stem)].append((split, image_path, label_path))

    if not groups:
        return {"groups": 0, "splits": {"train": 0, "valid": 0, "test": 0}}

    train_cut = int(train_ratio * 10000)
    val_cut = int((train_ratio + val_ratio) * 10000)
    assignments: dict[str, str] = {}
    for key in groups:
        bucket = stable_hash(key, seed) % 10000
        if bucket < train_cut:
            assignments[key] = "train"
        elif bucket < val_cut:
            assignments[key] = "valid"
        else:
            assignments[key] = "test"

    # Guarantee non-empty val/test when there are enough groups.
    counts = Counter(assignments.values())
    keys = sorted(groups)
    if counts["valid"] == 0 and len(keys) >= 2:
        assignments[keys[-1]] = "valid"
    counts = Counter(assignments.values())
    if counts["test"] == 0 and len(keys) >= 3:
        candidates = [key for key in keys if assignments[key] == "train"]
        if candidates:
            assignments[candidates[-1]] = "test"

    for split in ("train", "valid", "test"):
        ensure_dir(dataset_dir / split / "images")
        ensure_dir(dataset_dir / split / "labels")

    moved = Counter()
    for key, members in groups.items():
        target_split = assignments[key]
        for _old_split, image_path, label_path in members:
            destination_image = dataset_dir / target_split / "images" / image_path.name
            destination_label = dataset_dir / target_split / "labels" / label_path.name
            if image_path.resolve() != destination_image.resolve():
                shutil.move(str(image_path), str(destination_image))
            if label_path.exists():
                if label_path.resolve() != destination_label.resolve():
                    shutil.move(str(label_path), str(destination_label))
            else:
                destination_label.write_text("", encoding="utf-8")
            moved[target_split] += 1

    report = {
        "groups": len(groups),
        "assignments": {key: assignments[key] for key in sorted(assignments)},
        "splits": dict(moved),
    }
    with open(dataset_dir / "_grouped_split_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    if verbose:
        print(f"[+] Grouped re-split: {dict(moved)}")
    return report


# ---------------------------------------------------------------------------
# 6. Dataset expansion pack
# ---------------------------------------------------------------------------


@dataclass
class RoboflowSource:
    workspace: str
    project: str
    version: int
    name: str
    domain: str = "generic"
    license: str = "check_on_universe"
    classes_hint: list[str] = field(default_factory=list)
    note: str = ""
    enabled: bool = True
    segmentation: bool = True

    @property
    def url(self) -> str:
        return f"https://universe.roboflow.com/{self.workspace}/{self.project}"


@dataclass
class KaggleSource:
    handle: str
    name: str
    domain: str = "generic"
    license: str = "check_on_kaggle"
    classes_hint: list[str] = field(default_factory=list)
    note: str = ""
    enabled: bool = True

    @property
    def url(self) -> str:
        return f"https://www.kaggle.com/datasets/{self.handle}"


# Curated expansion sources. All are public at the time of writing; the
# downloader is best-effort and will skip a source that changed/removed a
# version instead of failing the whole run.
ROBOFLOW_EXPANSION: list[RoboflowSource] = [
    RoboflowSource(
        "bridgescience",
        "corrosion-instance-segmentation-feste",
        1,
        "rf_bridge_corrosion_instance_seg",
        domain="bridge",
        classes_hint=["corrosion"],
        note="1760 ảnh instance segmentation gỉ sét cầu/ket cấu thép.",
    ),
    RoboflowSource(
        "universitas-diponegoro-rfxta",
        "corrosion-hsmae",
        5,
        "rf_diponegoro_corrosion_seg",
        domain="industrial",
        classes_hint=["korosi"],
        note="3464 ảnh instance segmentation ăn mòn kim loại (nhãn 'korosi').",
    ),
    RoboflowSource(
        "omar-el-ghati-1f4cz",
        "rust-seg-2",
        1,
        "rf_omar_rust_seg",
        domain="industrial",
        classes_hint=["corrosion"],
        note="Bộ rust instance segmentation; version có thể đổi, có fallback latest.",
    ),
    RoboflowSource(
        "projet-industrie",
        "water-puddles-du0za",
        3,
        "rf_water_puddles_projet_industrie",
        domain="industrial",
        classes_hint=["puddle"],
        note="1207 ảnh instance segmentation vũng nước trên sàn bê tông/đá.",
    ),
    RoboflowSource(
        "hanyang-university-bd2kb",
        "puddle-segmentation",
        8,
        "rf_hanyang_puddle_seg",
        domain="outdoor",
        classes_hint=["puddle"],
        note="2419 ảnh instance segmentation vũng nước; domain khác hầm tàu.",
    ),
    RoboflowSource(
        "greenko-frnim",
        "paintpeeloff",
        9,
        "rf_greenko_paint_peeloff",
        domain="industrial",
        classes_hint=["Paint Peel Off"],
        note="365 ảnh box sơn bong tróc; box sẽ được chuyển thành polygon 4 điểm.",
        segmentation=False,
    ),
    RoboflowSource(
        "building-fault-detection-and-diagnostics",
        "paint-damage-det",
        1,
        "rf_paint_damage_det",
        domain="building",
        classes_hint=["Paint Damage"],
        note="1006 ảnh box hư hại sơn; domain tòa nhà, dùng có kiểm soát.",
        segmentation=False,
    ),
]

KAGGLE_EXPANSION: list[KaggleSource] = [
    KaggleSource(
        "wednesday233/corrosion-detect-dataset",
        "kaggle_ship_cabin_corrosion",
        domain="marine",
        license="MIT",
        classes_hint=["corrosion"],
        note="268 ảnh ăn mòn trong cabin tàu, nhãn YOLO box. Rất sát domain.",
    ),
    KaggleSource(
        "toqaalaaawad/metal-surfaces-defects",
        "kaggle_metal_surface_defects",
        domain="industrial",
        classes_hint=[
            "punching",
            "weld line",
            "crescent gap",
            "water spot",
            "oil spot",
            "silk spot",
            "inclusion",
            "rolled pit",
            "crease",
            "waist folding",
        ],
        note="GC10-DET + NEU, box labels. Chỉ các lớp water/oil spot map được.",
    ),
]


def _write_expansion_sidecar(
    target: Path,
    *,
    name: str,
    source: str,
    url: str,
    license_name: str,
    domain: str,
    class_names: Sequence[str],
    note: str = "",
    role: str = "train",
) -> None:
    write_source_sidecar(
        target,
        {
            "name": name,
            "source": source,
            "url": url,
            "license": license_name,
            "domain": domain,
            "class_names": list(class_names),
            "role": role,
            "note": note,
            "downloaded_at": now_iso(),
            "format": "yolo",
        },
    )


def _has_yolo_labels(root: Path) -> bool:
    ignored = {"classes.txt", "_darknet.labels"}
    return any(
        path.is_file() and path.name.lower() not in ignored
        for path in root.rglob("*.txt")
    )


def _download_roboflow_version(
    version: Any,
    target: Path,
    *,
    segmentation: bool,
) -> str:
    """Try segmentation export first, then detection boxes.

    Roboflow's `yolov8` export is boxes; `yolov8-seg` keeps polygons. Using the
    box export for an instance-seg project silently downgrades mask quality, so
    only fall back when the project truly has no seg export.
    """
    formats = ["yolov8-seg", "yolov8"] if segmentation else ["yolov8"]
    errors: list[str] = []
    for export_format in formats:
        try:
            try:
                version.download(export_format, location=str(target), overwrite=True)
            except TypeError:
                version.download(export_format, location=str(target))
            return export_format
        except Exception as exc:
            errors.append(f"{export_format}: {exc}")
    raise RuntimeError("; ".join(errors))


def download_expansion_pack(
    dest_dir: str | Path,
    roboflow_api_key: str | None = None,
    *,
    include_roboflow: bool = True,
    include_kaggle: bool = True,
    force: bool = False,
    dry_run: bool = False,
    max_roboflow: int | None = None,
    max_kaggle: int | None = None,
    verbose: bool = True,
) -> list[Path]:
    """Download the curated expansion pack into `dest_dir`.

    Idempotent: a source folder that already contains YOLO labels is skipped
    unless `force=True`. Every downloaded folder gets a sidecar JSON so the
    merger can resolve class names even when the source has no data.yaml.
    """
    dest_dir = ensure_dir(dest_dir)
    downloaded: list[Path] = []

    if include_roboflow:
        selected = [source for source in ROBOFLOW_EXPANSION if source.enabled]
        if max_roboflow is not None:
            selected = selected[:max_roboflow]
        if selected and not roboflow_api_key:
            if verbose:
                print("[!] Không có ROBOFLOW_API_KEY; bỏ qua Roboflow expansion.")
        elif selected:
            if dry_run:
                for source in selected:
                    print(f"[dry-run] Roboflow {source.workspace}/{source.project} v{source.version} -> {dest_dir / source.name}")
            else:
                from roboflow import Roboflow

                rf = Roboflow(api_key=roboflow_api_key)
                for source in selected:
                    target = dest_dir / source.name
                    if target.exists() and _has_yolo_labels(target) and not force:
                        if verbose:
                            print(f"[=] Đã có, bỏ qua: {target}")
                        downloaded.append(target)
                        continue
                    if target.exists() and force:
                        shutil.rmtree(target)
                    target.mkdir(parents=True, exist_ok=True)
                    project = None
                    try:
                        if verbose:
                            print(f"[*] Roboflow: {source.workspace}/{source.project} v{source.version}")
                        project = rf.workspace(source.workspace).project(source.project)
                        version = project.version(source.version)
                        _download_roboflow_version(
                            version, target, segmentation=source.segmentation
                        )
                    except Exception as exc:
                        if verbose:
                            print(f"[!] Không tải được version {source.version}: {exc}")
                        try:
                            if project is None:
                                raise
                            versions = project.versions()
                            latest = max(versions, key=lambda item: int(getattr(item, "version", 0)))
                            if verbose:
                                print(f"[*] Thử version mới nhất: {getattr(latest, 'version', '?')}")
                            _download_roboflow_version(
                                latest, target, segmentation=source.segmentation
                            )
                        except Exception as fallback_exc:
                            if verbose:
                                print(f"[!] Bỏ qua {source.name}: {fallback_exc}")
                            continue
                    if not _has_yolo_labels(target):
                        if verbose:
                            print(f"[!] {source.name}: tải xong nhưng không thấy file nhãn .txt")
                        continue
                    _write_expansion_sidecar(
                        target,
                        name=source.name,
                        source="roboflow",
                        url=source.url,
                        license_name=source.license,
                        domain=source.domain,
                        class_names=source.classes_hint,
                        note=source.note,
                    )
                    downloaded.append(target)

    if include_kaggle:
        selected = [source for source in KAGGLE_EXPANSION if source.enabled]
        if max_kaggle is not None:
            selected = selected[:max_kaggle]
        if selected:
            if dry_run:
                for source in selected:
                    print(f"[dry-run] Kaggle {source.handle} -> {dest_dir / source.name}")
            else:
                try:
                    import kagglehub
                except ImportError:
                    kagglehub = None
                    if verbose:
                        print("[!] Chưa cài kagglehub; bỏ qua Kaggle expansion.")
                if kagglehub is not None:
                    for source in selected:
                        target = dest_dir / source.name
                        if target.exists() and _has_yolo_labels(target) and not force:
                            if verbose:
                                print(f"[=] Đã có, bỏ qua: {target}")
                            downloaded.append(target)
                            continue
                        if target.exists() and force:
                            shutil.rmtree(target)
                        try:
                            if verbose:
                                print(f"[*] Kaggle: {source.handle}")
                            cached = Path(kagglehub.dataset_download(source.handle))
                            shutil.copytree(cached, target, dirs_exist_ok=True)
                        except Exception as exc:
                            if verbose:
                                print(f"[!] Bỏ qua Kaggle {source.handle}: {exc}")
                            continue
                        if not _has_yolo_labels(target):
                            if verbose:
                                print(f"[!] {source.name}: không thấy nhãn .txt; có thể là dataset classification.")
                            continue
                        _write_expansion_sidecar(
                            target,
                            name=source.name,
                            source="kaggle",
                            url=source.url,
                            license_name=source.license,
                            domain=source.domain,
                            class_names=source.classes_hint,
                            note=source.note,
                        )
                        downloaded.append(target)

    if verbose:
        print(f"\n[+] Expansion pack: {len(downloaded)} source sẵn sàng trong {dest_dir}")
    return downloaded


def discover_expansion_sources(root: str | Path) -> list[SourceSpec]:
    """Turn downloaded folders into SourceSpec objects using sidecar metadata."""
    root = Path(root)
    specs: list[SourceSpec] = []
    if not root.is_dir():
        return specs
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith("_"):
            continue
        sidecar = read_source_sidecar(child)
        if not sidecar and not _has_yolo_labels(child):
            continue
        specs.append(
            SourceSpec(
                path=child,
                name=safe_name(sidecar.get("name", child.name)),
                class_names=None,
                role=sidecar.get("role", "train"),
                domain=sidecar.get("domain", "generic"),
                license=sidecar.get("license", "unknown"),
                source_url=sidecar.get("url", ""),
                note=sidecar.get("note", ""),
            )
        )
    return specs


def _safe_extract_archive(archive: Path, dest_dir: Path) -> None:
    """Extract zip/tar while rejecting path traversal outside `dest_dir`."""
    dest_root = dest_dir.resolve()
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                target = (dest_root / member.filename).resolve()
                if target != dest_root and dest_root not in target.parents:
                    raise ValueError(f"Archive chứa đường dẫn không an toàn: {member.filename}")
            zf.extractall(dest_root)
        return

    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_root / member.name).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ValueError(f"Archive chứa đường dẫn không an toàn: {member.name}")
        try:
            tf.extractall(dest_root, filter="data")
        except TypeError:  # Python < 3.12
            tf.extractall(dest_root)


def ingest_manual_archives(
    inbox_dir: str | Path,
    dest_dir: str | Path,
    *,
    force: bool = False,
    verbose: bool = True,
) -> list[Path]:
    """Extract zips/tars dropped into an inbox folder and register them.

    Use this for datasets that require a login/manual download (MaVeCoDD,
    LIACI, internal ship photos). The archive must contain a YOLO folder
    (`data.yaml`, or `images/ + labels/`).
    """
    inbox_dir = ensure_dir(inbox_dir)
    dest_dir = ensure_dir(dest_dir)
    imported: list[Path] = []
    archives = sorted(
        [
            path
            for path in inbox_dir.iterdir()
            if path.is_file()
            and (
                path.suffix.lower() == ".zip"
                or path.name.lower().endswith((".tar.gz", ".tgz", ".tar"))
            )
        ]
    )
    for archive in archives:
        target = dest_dir / safe_name(archive.stem)
        if target.exists() and not force:
            if verbose:
                print(f"[=] Đã ingest, bỏ qua: {archive.name}")
            imported.append(target)
            continue
        if target.exists() and force:
            shutil.rmtree(target)
        temp_dir = dest_dir / f"_extract_{safe_name(archive.stem)}"
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
        try:
            _safe_extract_archive(archive, temp_dir)
            source_root = _find_yolo_root(temp_dir)
            if source_root is None:
                if verbose:
                    print(f"[!] {archive.name}: không thấy data.yaml hoặc images/ + labels/.")
                continue
            shutil.move(str(source_root), str(target))
            names = class_names_from_classes_txt(target)
            if not names:
                yaml_candidates = list(target.rglob("data.yaml"))
                if yaml_candidates:
                    names = class_names_from_yaml(read_yaml(yaml_candidates[0]))
            _write_expansion_sidecar(
                target,
                name=target.name,
                source="manual_archive",
                url=str(archive),
                license_name="check_manually",
                domain="generic",
                class_names=names,
                note="Imported from manual inbox.",
            )
            imported.append(target)
            if verbose:
                print(f"[+] Ingest {archive.name} -> {target}")
        except Exception as exc:
            if verbose:
                print(f"[!] Lỗi ingest {archive.name}: {exc}")
        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
    return imported


def _find_yolo_root(root: Path) -> Path | None:
    if (root / "data.yaml").is_file() or (root / "dataset.yaml").is_file():
        return root
    if (root / "images").is_dir() and (root / "labels").is_dir():
        return root
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "data.yaml").is_file() or (child / "dataset.yaml").is_file():
            return child
        if (child / "images").is_dir() and (child / "labels").is_dir():
            return child
    flat = find_flat_dirs(root)
    if flat:
        return flat[0].parent
    return None


def prepare_mask_dataset(
    images_dir: str | Path,
    masks_dir: str | Path,
    output_dir: str | Path,
    *,
    class_name: str = "corrosion",
    min_contour_area: float = 36.0,
) -> Path:
    """Convert a binary/RGB mask-pair dataset to YOLO-seg using the legacy converter.

    This is the bridge for MaVeCoDD / Ortiz-style academic datasets:
    `images/*.jpg` + `masks/*.png` -> `train/images`, `train/labels`, data.yaml.
    """
    legacy = get_legacy_pipeline(required=True)
    output_dir = Path(output_dir)
    legacy.convert_binary_mask_dataset_to_yolo_seg(
        raw_images_dir=Path(images_dir),
        mask_images_dir=Path(masks_dir),
        output_yolo_dir=output_dir,
        target_class_name=class_name,
        min_contour_area=min_contour_area,
    )
    _write_expansion_sidecar(
        output_dir,
        name=safe_name(output_dir.name),
        source="mask_pairs",
        url=str(Path(images_dir).parent),
        license_name="check_manually",
        domain="marine",
        class_names=[class_name],
        note="Converted from binary/RGB masks via legacy converter.",
    )
    return output_dir


def register_background_folder(
    images_dir: str | Path,
    dest_dir: str | Path,
    *,
    name: str = "background_clean_holds",
    verbose: bool = True,
) -> Path:
    """Register clean-hold images as background/negative training samples.

    Background images are essential for reducing false positives on clean
    holds. They are copied with empty label files and a sidecar role=background.
    """
    images_dir = Path(images_dir)
    target = ensure_dir(Path(dest_dir) / safe_name(name))
    target_images = ensure_dir(target / "images")
    target_labels = ensure_dir(target / "labels")
    count = 0
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
            continue
        shutil.copy2(image_path, target_images / image_path.name)
        (target_labels / f"{image_path.stem}.txt").write_text("", encoding="utf-8")
        count += 1
    _write_expansion_sidecar(
        target,
        name=name,
        source="manual_background",
        url=str(images_dir),
        license_name="check_manually",
        domain="marine",
        class_names=list(UNIFIED_CLASSES.values()),
        note="Clean hold images used as background/negatives.",
        role="background",
    )
    if verbose:
        print(f"[+] Background folder: {count} ảnh -> {target}")
    return target


# ---------------------------------------------------------------------------
# 7. Tier 1 data audit
# ---------------------------------------------------------------------------


@dataclass
class DatasetAuditConfig:
    min_polygon_area_norm: float = 1e-7
    min_points: int = 3
    max_points: int = 2000
    require_val: bool = True
    min_val_images: int = 20
    min_class_instances: int = 10
    check_images: bool = True
    image_check_sample: int = 200
    duplicate_check: bool = True
    strict_leakage: bool = False
    require_all_classes: bool = False
    max_issues: int = 200


class DatasetAuditor:
    """Deterministic Tier 1 data audit.

    Checks the dataset contract, not the model:
      - taxonomy integrity (fine -> family)
      - data.yaml / split resolution
      - polygon geometry and class-id range
      - class coverage in train/valid
      - exact duplicate images and cross-split leakage
      - orphan labels / missing labels / empty labels
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        taxonomy: HybridTaxonomy | None = None,
        config: DatasetAuditConfig | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.taxonomy = taxonomy or HybridTaxonomy()
        self.config = config or DatasetAuditConfig()
        self.issues: list[ValidationIssue] = []
        self.suppressed = 0

    def add_issue(
        self,
        severity: str,
        code: str,
        message: str,
        path: str | Path | None = None,
        **context: Any,
    ) -> None:
        if len(self.issues) >= self.config.max_issues:
            self.suppressed += 1
            return
        self.issues.append(
            ValidationIssue(
                severity=severity,
                code=code,
                message=message,
                path=str(path) if path else None,
                context=context,
            )
        )

    def audit(self) -> dict[str, Any]:
        for issue in self.taxonomy.validate():
            self.add_issue(issue.severity, issue.code, issue.message, issue.path, **issue.context)

        report: dict[str, Any] = {
            "dataset_dir": str(self.dataset_dir),
            "yaml_path": None,
            "classes": {str(key): value for key, value in UNIFIED_CLASSES.items()},
            "taxonomy": self.taxonomy.to_dict(),
            "splits": {},
            "totals": {},
            "duplicates": {},
            "issues": [],
            "suppressed_issues": 0,
            "counts_by_severity": {},
            "passed": False,
        }

        try:
            yaml_path = find_dataset_yaml(self.dataset_dir)
            data_cfg = read_yaml(yaml_path)
            root, splits, names = resolve_dataset_splits(self.dataset_dir, data_cfg)
            report["yaml_path"] = str(yaml_path)
            report["dataset_root"] = str(root)
            report["dataset_class_names"] = names
        except Exception as exc:
            self.add_issue("error", "data.yaml_unreadable", f"Không đọc được dataset: {exc}", self.dataset_dir)
            report["issues"] = [issue.to_dict() for issue in self.issues]
            report["counts_by_severity"] = dict(Counter(issue.severity for issue in self.issues))
            report["suppressed_issues"] = self.suppressed
            return report

        if [normalize_class_name(name) for name in names] != [
            normalize_class_name(name) for name in UNIFIED_CLASSES.values()
        ]:
            self.add_issue(
                "warning",
                "data.class_names_mismatch",
                "Tên lớp trong data.yaml không khớp chính xác danh sách lớp chuẩn; "
                "audit vẫn chạy theo ID nhưng model contract cần được kiểm tra.",
                yaml_path,
                dataset_names=names,
                expected=list(UNIFIED_CLASSES.values()),
            )

        if not splits:
            self.add_issue("error", "data.no_splits", "Không tìm thấy split train/valid/test.", self.dataset_dir)

        for split in ("train", "valid", "test"):
            if split not in splits:
                if split == "valid" and self.config.require_val:
                    self.add_issue("error", "data.missing_valid_split", "Thiếu split valid.", self.dataset_dir)
                elif split != "test":
                    self.add_issue("warning", f"data.missing_{split}_split", f"Thiếu split {split}.", self.dataset_dir)
                continue
            image_dir, label_dir = splits[split]
            report["splits"][split] = self._audit_split(split, image_dir, label_dir, names)

        totals = {
            "images": sum(stat["images"] for stat in report["splits"].values()),
            "labels": sum(stat["labels"] for stat in report["splits"].values()),
            "instances": sum(stat["instances"] for stat in report["splits"].values()),
            "empty_labels": sum(stat["empty_labels"] for stat in report["splits"].values()),
            "missing_labels": sum(stat["missing_labels"] for stat in report["splits"].values()),
            "orphan_labels": sum(stat["orphan_labels"] for stat in report["splits"].values()),
            "invalid_lines": sum(stat["invalid_lines"] for stat in report["splits"].values()),
        }
        report["totals"] = totals

        if totals["images"] == 0:
            self.add_issue("error", "data.empty_dataset", "Dataset không có ảnh nào.", self.dataset_dir)
        if self.config.require_val and report["splits"].get("valid", {}).get("images", 0) < self.config.min_val_images:
            self.add_issue(
                "error",
                "data.valid_too_small",
                f"Split valid có ít hơn {self.config.min_val_images} ảnh.",
                self.dataset_dir,
                valid_images=report["splits"].get("valid", {}).get("images", 0),
            )

        self._audit_coverage(report)
        if self.config.duplicate_check:
            report["duplicates"] = self._audit_duplicates(splits)
        else:
            report["duplicates"] = {"enabled": False}

        errors = [issue for issue in self.issues if issue.severity == "error"]
        report["issues"] = [issue.to_dict() for issue in self.issues]
        report["counts_by_severity"] = dict(Counter(issue.severity for issue in self.issues))
        report["suppressed_issues"] = self.suppressed
        report["passed"] = len(errors) == 0
        return report

    def _audit_split(
        self,
        split: str,
        image_dir: Path,
        label_dir: Path,
        names: Sequence[str],
    ) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "images_dir": str(image_dir),
            "labels_dir": str(label_dir),
            "images": 0,
            "labels": 0,
            "instances": 0,
            "empty_labels": 0,
            "missing_labels": 0,
            "orphan_labels": 0,
            "invalid_lines": 0,
            "class_instances": {str(key): 0 for key in UNIFIED_CLASSES},
            "class_images": {str(key): 0 for key in UNIFIED_CLASSES},
            "image_decode_failures": 0,
        }
        image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        images: dict[str, Path] = {}
        if image_dir.is_dir():
            for path in image_dir.iterdir():
                if path.is_file() and path.suffix.lower() in image_suffixes:
                    images[path.stem] = path
        labels: dict[str, Path] = {}
        if label_dir.is_dir():
            for path in label_dir.glob("*.txt"):
                labels[path.stem] = path

        stats["images"] = len(images)
        stats["labels"] = len(labels)
        stats["orphan_labels"] = len(set(labels) - set(images))
        stats["missing_labels"] = len(set(images) - set(labels))

        if stats["orphan_labels"]:
            self.add_issue(
                "warning",
                f"data.{split}_orphan_labels",
                f"{stats['orphan_labels']} file nhãn không có ảnh tương ứng trong split {split}.",
                label_dir,
            )
        if stats["missing_labels"]:
            self.add_issue(
                "warning",
                f"data.{split}_missing_labels",
                f"{stats['missing_labels']} ảnh không có file nhãn trong split {split} "
                "(có thể là background; nếu không, hãy kiểm tra export).",
                image_dir,
            )

        class_images: dict[int, set[str]] = defaultdict(set)
        for stem, label_path in labels.items():
            if stem not in images:
                continue
            raw_lines = label_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if not raw_lines:
                stats["empty_labels"] += 1
                continue
            for line_number, line in enumerate(raw_lines, start=1):
                parsed = parse_yolo_line(line)
                if parsed is None:
                    stats["invalid_lines"] += 1
                    self.add_issue(
                        "error",
                        f"data.{split}_invalid_line",
                        f"Dòng nhãn không hợp lệ (cần class_id + tối thiểu 4 số).",
                        label_path,
                        line=line_number,
                    )
                    continue
                class_id, coords = parsed
                if class_id < 0 or class_id >= len(names):
                    stats["invalid_lines"] += 1
                    self.add_issue(
                        "error",
                        f"data.{split}_class_id_out_of_range",
                        f"class_id={class_id} nằm ngoài [0, {len(names) - 1}].",
                        label_path,
                        line=line_number,
                    )
                    continue
                if len(coords) == 4:
                    if coords[2] <= 0.0 or coords[3] <= 0.0:
                        stats["invalid_lines"] += 1
                        self.add_issue(
                            "error",
                            f"data.{split}_zero_area_box",
                            "Box có width/height <= 0.",
                            label_path,
                            line=line_number,
                        )
                        continue
                else:
                    if len(coords) < 6 or len(coords) % 2 != 0:
                        stats["invalid_lines"] += 1
                        self.add_issue(
                            "error",
                            f"data.{split}_odd_polygon",
                            "Polygon phải có số toạ độ chẵn và >= 6.",
                            label_path,
                            line=line_number,
                            num_coords=len(coords),
                        )
                        continue
                    if len(coords) > self.config.max_points * 2:
                        self.add_issue(
                            "warning",
                            f"data.{split}_polygon_too_many_points",
                            f"Polygon có {len(coords) // 2} điểm (> {self.config.max_points}).",
                            label_path,
                            line=line_number,
                        )
                    area = polygon_area(coords)
                    if area < self.config.min_polygon_area_norm:
                        stats["invalid_lines"] += 1
                        self.add_issue(
                            "warning",
                            f"data.{split}_tiny_polygon",
                            f"Polygon có diện tích chuẩn hóa quá nhỏ ({area:.2e}).",
                            label_path,
                            line=line_number,
                        )
                        continue

                if any(not math.isfinite(value) for value in coords):
                    stats["invalid_lines"] += 1
                    self.add_issue(
                        "error",
                        f"data.{split}_non_finite_coord",
                        "Toạ độ chứa NaN/Inf.",
                        label_path,
                        line=line_number,
                    )
                    continue
                if any(value < -1e-4 or value > 1.0 + 1e-4 for value in coords):
                    self.add_issue(
                        "warning",
                        f"data.{split}_coord_out_of_range",
                        "Toạ độ nằm ngoài [0, 1]; merger sẽ clamp nhưng nên kiểm tra lại nguồn.",
                        label_path,
                        line=line_number,
                    )

                stats["instances"] += 1
                stats["class_instances"][str(class_id)] += 1
                class_images[class_id].add(stem)

        for class_id, stems in class_images.items():
            stats["class_images"][str(class_id)] = len(stems)

        if self.config.check_images and images:
            sample = list(images.values())[: self.config.image_check_sample]
            failures: list[Path] = []
            for image_path in sample:
                if imread_any(image_path, cv2.IMREAD_REDUCED_COLOR_2) is None:
                    failures.append(image_path)
            stats["image_decode_failures"] = len(failures)
            if failures:
                # One aggregated issue: a sync/lock storm should not produce
                # thousands of identical errors.
                self.add_issue(
                    "error",
                    f"data.{split}_image_decode_failure",
                    f"{len(failures)}/{len(sample)} ảnh không decode được "
                    f"(ví dụ: {failures[0].name}). Kiểm tra file hỏng hoặc đang bị khoá.",
                    failures[0],
                )
        return stats

    def _audit_coverage(self, report: dict[str, Any]) -> None:
        train = report["splits"].get("train", {})
        valid = report["splits"].get("valid", {})
        train_counts = train.get("class_instances", {})
        valid_counts = valid.get("class_instances", {})
        for class_id, class_name in UNIFIED_CLASSES.items():
            key = str(class_id)
            train_count = int(train_counts.get(key, 0))
            valid_count = int(valid_counts.get(key, 0))
            missing_severity = "error" if self.config.require_all_classes else "warning"
            if train_count == 0:
                self.add_issue(
                    missing_severity,
                    "data.class_missing_train",
                    f"Lớp {class_id} ({class_name}) không có instance nào trong train.",
                )
            if valid_count == 0:
                self.add_issue(
                    missing_severity,
                    "data.class_missing_valid",
                    f"Lớp {class_id} ({class_name}) không có instance nào trong valid; "
                    "không thể đánh giá Tier 2 cho lớp này.",
                )
            elif valid_count < self.config.min_class_instances:
                self.add_issue(
                    "warning",
                    "data.class_low_valid",
                    f"Lớp {class_id} ({class_name}) chỉ có {valid_count} instance trong valid "
                    f"(< {self.config.min_class_instances}); metric sẽ rất nhiễu.",
                )

        total_images = report["totals"].get("images", 0)
        if total_images:
            train_ratio = train.get("images", 0) / total_images
            valid_ratio = valid.get("images", 0) / total_images
            if train_ratio < 0.5:
                self.add_issue(
                    "warning",
                    "data.train_ratio_low",
                    f"Train chỉ chiếm {train_ratio:.1%} tổng ảnh.",
                )
            if valid_ratio < 0.05:
                self.add_issue(
                    "warning",
                    "data.valid_ratio_low",
                    f"Valid chỉ chiếm {valid_ratio:.1%} tổng ảnh.",
                )

    def _audit_duplicates(self, splits: dict[str, tuple[Path, Path]]) -> dict[str, Any]:
        hash_groups: dict[str, list[tuple[str, Path]]] = defaultdict(list)
        base_groups: dict[str, set[str]] = defaultdict(set)
        unreadable = 0
        for split, (image_dir, _label_dir) in splits.items():
            if not image_dir.is_dir():
                continue
            for image_path in image_dir.iterdir():
                if not image_path.is_file() or image_path.suffix.lower() not in {
                    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
                }:
                    continue
                image_hash = dhash_image(image_path)
                if image_hash is None:
                    unreadable += 1
                    continue
                hash_groups[image_hash].append((split, image_path))
                base_groups[base_stem(image_path.stem)].add(split)

        duplicate_groups = {key: value for key, value in hash_groups.items() if len(value) > 1}
        cross_split_groups = {
            key: value for key, value in duplicate_groups.items() if len({split for split, _ in value}) > 1
        }
        base_cross = {key: sorted(value) for key, value in base_groups.items() if len(value) > 1}
        duplicate_images = sum(len(value) - 1 for value in duplicate_groups.values())
        cross_split_images = sum(len(value) - 1 for value in cross_split_groups.values())

        if duplicate_groups:
            self.add_issue(
                "warning",
                "data.duplicate_images",
                f"{duplicate_images} ảnh trùng hash (dHash) trong {len(duplicate_groups)} nhóm.",
                context={"groups": len(duplicate_groups)},
            )
        if cross_split_groups:
            severity = "error" if self.config.strict_leakage else "warning"
            self.add_issue(
                severity,
                "data.cross_split_duplicates",
                f"{cross_split_images} ảnh trùng hash xuất hiện ở nhiều split (leakage).",
                context={
                    "groups": len(cross_split_groups),
                    "examples": [
                        {
                            "hash": key,
                            "files": [f"{split}:{path.name}" for split, path in value[:4]],
                        }
                        for key, value in list(cross_split_groups.items())[:10]
                    ],
                },
            )
        if base_cross:
            self.add_issue(
                "warning",
                "data.base_stem_cross_split",
                f"{len(base_cross)} nhóm ảnh gốc (bỏ hậu tố .rf.) xuất hiện ở nhiều split; "
                "có thể là augmentation leakage.",
                context={
                    "examples": [
                        {"group": key, "splits": value} for key, value in list(base_cross.items())[:10]
                    ]
                },
            )
        return {
            "enabled": True,
            "unreadable_images": unreadable,
            "unique_hashes": len(hash_groups),
            "duplicate_groups": len(duplicate_groups),
            "duplicate_images": duplicate_images,
            "cross_split_groups": len(cross_split_groups),
            "cross_split_images": cross_split_images,
            "base_stem_cross_split_groups": len(base_cross),
            "cross_split_examples": [
                {
                    "hash": key,
                    "files": [f"{split}:{path.name}" for split, path in value[:4]],
                }
                for key, value in list(cross_split_groups.items())[:10]
            ],
        }


def format_data_audit_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Hybrid 2-Tier — Tier 1 Data Audit",
        "",
        f"- Dataset: `{report.get('dataset_dir')}`",
        f"- YAML: `{report.get('yaml_path')}`",
        f"- Kết quả: **{'PASS' if report.get('passed') else 'FAIL'}**",
        "",
        "## Split summary",
        "",
        "| Split | Images | Labels | Instances | Empty labels | Missing labels | Orphan labels | Invalid lines |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "valid", "test"):
        stat = report.get("splits", {}).get(split)
        if not stat:
            continue
        lines.append(
            f"| {split} | {stat['images']} | {stat['labels']} | {stat['instances']} | "
            f"{stat['empty_labels']} | {stat['missing_labels']} | {stat['orphan_labels']} | "
            f"{stat['invalid_lines']} |"
        )
    lines += [
        "",
        "## Class distribution (instances)",
        "",
        "| ID | Class | Train | Valid | Test |",
        "|---|---|---:|---:|---:|",
    ]
    for class_id, class_name in UNIFIED_CLASSES.items():
        key = str(class_id)
        train = report.get("splits", {}).get("train", {}).get("class_instances", {}).get(key, 0)
        valid = report.get("splits", {}).get("valid", {}).get("class_instances", {}).get(key, 0)
        test = report.get("splits", {}).get("test", {}).get("class_instances", {}).get(key, 0)
        lines.append(f"| {class_id} | {class_name} | {train} | {valid} | {test} |")

    duplicates = report.get("duplicates", {})
    if duplicates.get("enabled"):
        lines += [
            "",
            "## Duplicate / leakage",
            "",
            f"- Unique dHash: {duplicates.get('unique_hashes', 0)}",
            f"- Duplicate groups: {duplicates.get('duplicate_groups', 0)} "
            f"({duplicates.get('duplicate_images', 0)} ảnh thừa)",
            f"- Cross-split duplicate groups: {duplicates.get('cross_split_groups', 0)} "
            f"({duplicates.get('cross_split_images', 0)} ảnh)",
            f"- Base-stem cross-split groups: {duplicates.get('base_stem_cross_split_groups', 0)}",
        ]

    lines += ["", "## Issues", ""]
    issues = report.get("issues", [])
    if not issues:
        lines.append("Không có issue nào.")
    else:
        lines += ["| Severity | Code | Message |", "|---|---|---|"]
        for issue in issues[:50]:
            message = str(issue.get("message", "")).replace("|", "\\|")
            lines.append(f"| {issue.get('severity')} | {issue.get('code')} | {message} |")
        if len(issues) > 50:
            lines.append(f"| ... | ... | Còn {len(issues) - 50} issue khác trong JSON. |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 8. Tier 2 model audit: fine-class mAP + family-level instance F1
# ---------------------------------------------------------------------------


def gpu_report() -> dict[str, Any]:
    """What accelerator Ultralytics will actually pick, and why.

    Colab defaults to a CPU runtime; `torch.cuda.is_available()` is the only
    reliable signal. A CUDA build with no GPU and a CPU build with a GPU both
    report False, so the reason string names both fixes.
    """
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {
            "torch": None,
            "torch_cuda": None,
            "cuda_available": False,
            "device_count": 0,
            "device_name": "",
            "selected": "cpu",
            "reason": f"import torch thất bại: {exc}",
        }
    available = bool(torch.cuda.is_available())
    reason = ""
    if not available:
        reason = (
            "Không thấy CUDA. Kiểm tra Runtime > Change runtime type > T4 GPU; "
            "nếu runtime đã là GPU thì torch đang là bản CPU: "
            "pip install -q --force-reinstall torch torchvision --index-url "
            "https://download.pytorch.org/whl/cu124"
        )
    return {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": available,
        "device_count": torch.cuda.device_count() if available else 0,
        "device_name": torch.cuda.get_device_name(0) if available else "",
        "selected": 0 if available else "cpu",
        "reason": reason,
    }


def resolve_device(device: str | int | None = None) -> str | int:
    """Explicit device, else GPU 0 when available, else CPU.

    Ultralytics already auto-selects, but passing the value explicitly makes the
    chosen device visible in the report instead of an invisible fallback.
    """
    if device is not None:
        return device
    return 0 if gpu_report()["cuda_available"] else "cpu"


def parse_device(value: str | int | None) -> str | int | None:
    """``"0"`` -> ``0`` so Ultralytics gets an index, not a string."""
    if value is None:
        return None
    text = str(value).strip()
    return int(text) if text.isdigit() else text


def summarize_metric(metric: Any, names: dict[int, str]) -> dict[str, Any]:
    """Honest mAP from one Ultralytics `Metric` (mask or box).

    `ap_class_index` lists the class ids that actually have GT, and `all_ap`
    has one row per entry in the same order. Classes with no GT are not rows at
    all, so averaging `all_ap` is already the present-class mean. `Metric.maps`
    cannot be used: it is sized by `Metric.nc`, which Ultralytics leaves at 0.

    `ap_class_index` is a numpy array, so `x or []` raises "truth value of an
    array is ambiguous" — check for None explicitly.
    """
    ids: list[int] = []
    if metric is not None:
        raw_ids = getattr(metric, "ap_class_index", None)
        if raw_ids is not None:
            ids = [int(i) for i in np.asarray(raw_ids).ravel()]

    all_ap = getattr(metric, "all_ap", None) if metric is not None else None
    ap = np.asarray(all_ap, dtype=np.float64) if all_ap is not None else np.empty((0, 10))
    if ap.ndim != 2 or ap.shape[0] != len(ids):
        ap = np.empty((0, 10))

    per_class = {
        str(names.get(class_id, class_id)): float(ap[row].mean())
        for row, class_id in enumerate(ids)
        if ap.shape[0] > row
    }
    total_classes = len(names)
    map50_95 = float(ap.mean()) if ap.shape[0] else 0.0
    return {
        "classes_present": [str(names.get(i, i)) for i in ids],
        "classes_absent": [str(names.get(i, i)) for i in range(total_classes) if i not in ids],
        "map50_95": map50_95,
        "map50": float(ap[:, 0].mean()) if ap.shape[0] else 0.0,
        "map75": float(ap[:, 5].mean()) if ap.shape[0] else 0.0,
        "per_class_map50_95": per_class,
        # Pessimistic contract view: an absent class contributes 0.
        "map50_95_all_classes": float(map50_95 * ap.shape[0] / total_classes) if total_classes and ap.shape[0] else 0.0,
    }


class FineClassValidator:
    """Native Ultralytics segmentation validation (Tier 2 metrics)."""

    def __init__(
        self,
        weights: str | Path,
        data_yaml: str | Path,
        output_dir: str | Path | None = None,
        *,
        imgsz: int = 640,
        batch: int = 16,
        device: str | int | None = None,
        plots: bool = False,
        conf: float = 0.001,
        iou: float = 0.6,
    ) -> None:
        self.weights = Path(weights)
        self.data_yaml = Path(data_yaml)
        self.output_dir = Path(output_dir) if output_dir else self.data_yaml.parent / "hybrid_validation"
        self.imgsz = imgsz
        self.batch = batch
        self.device = device
        self.plots = plots
        self.conf = conf
        self.iou = iou

    def run(self, split: str = "val") -> dict[str, Any]:
        from ultralytics import YOLO

        model = YOLO(str(self.weights))
        results = model.val(
            data=str(self.data_yaml),
            split=split,
            imgsz=self.imgsz,
            batch=self.batch,
            device=self.device,
            conf=self.conf,
            iou=self.iou,
            plots=self.plots,
            project=str(self.output_dir),
            name="fine_class_val",
            exist_ok=True,
            verbose=False,
        )
        names = dict(getattr(model, "names", {}) or {})
        seg_summary = summarize_metric(getattr(results, "seg", None), names)
        box_summary = summarize_metric(getattr(results, "box", None), names)
        seg = getattr(results, "seg", None)
        box = getattr(results, "box", None)

        results_dict = dict(getattr(results, "results_dict", {}) or {})
        return {
            "weights": str(self.weights),
            "data_yaml": str(self.data_yaml),
            "split": split,
            "save_dir": str(getattr(results, "save_dir", "")),
            "seg_map50_95": seg_summary["map50_95"],
            "seg_map50": seg_summary["map50"],
            "seg_map75": seg_summary["map75"],
            "seg_map50_95_all_classes": seg_summary["map50_95_all_classes"],
            "classes_present": seg_summary["classes_present"],
            "classes_absent": seg_summary["classes_absent"],
            "seg_mean_precision": float(getattr(seg, "mp", 0.0)) if seg is not None else 0.0,
            "seg_mean_recall": float(getattr(seg, "mr", 0.0)) if seg is not None else 0.0,
            "box_map50_95": box_summary["map50_95"],
            "box_map50": box_summary["map50"],
            "per_class_seg_map50_95": seg_summary["per_class_map50_95"],
            "per_class_box_map50_95": box_summary["per_class_map50_95"],
            "results_dict": {str(key): float(value) for key, value in results_dict.items() if isinstance(value, (int, float))},
            "speed_ms": getattr(results, "speed", {}),
        }


def greedy_match(iou: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Greedy class-agnostic instance matching, highest-confidence first.

    Rows of `iou` are predictions sorted by confidence; columns are GT.
    """
    if iou.size == 0:
        return []
    used_gt: set[int] = set()
    matches: list[tuple[int, int]] = []
    for pred_index in range(iou.shape[0]):
        candidates = iou[pred_index].copy()
        if used_gt:
            candidates[list(used_gt)] = -1.0
        gt_index = int(np.argmax(candidates))
        if candidates[gt_index] >= threshold:
            matches.append((pred_index, gt_index))
            used_gt.add(gt_index)
    return matches


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def select_evaluation_images(
    image_paths: Sequence[Path],
    max_images: int | None = None,
    *,
    seed: int = 42,
) -> list[Path]:
    """Choose Tier 1 evaluation images.

    `None` means every image (the gate default). A subset is a seeded random
    sample, never a sorted prefix: valid/ filenames cluster by source, so a
    prefix silently drops whole families from the report.
    """
    ordered = sorted(image_paths)
    if max_images is None or max_images >= len(ordered):
        return ordered
    if max_images <= 0:
        raise ValueError("max_images phải > 0 hoặc None")
    return sorted(random.Random(seed).sample(ordered, max_images))


class FamilyLevelEvaluator:
    """Tier 1 evaluation by collapsing fine predictions to families.

    Why a custom evaluator:
      Ultralytics mAP is per-class and cannot tell you "the model found the
      right defect but chose the wrong family". This evaluator matches
      instances class-agnostically by mask IoU, then scores:
        - family P/R/F1 (Tier 1)
        - fine P/R/F1 (Tier 2 instance-level)
        - cross-family confusion rate (right object, wrong family)
    It complements, not replaces, `model.val()`.
    """

    def __init__(
        self,
        weights: str | Path,
        data_yaml: str | Path,
        output_dir: str | Path | None = None,
        *,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.6,
        max_images: int | None = None,
        mask_size: int = 384,
        iou_thresholds: Sequence[float] = (0.3, 0.5, 0.75),
        device: str | int | None = None,
        seed: int = 42,
    ) -> None:
        self.weights = Path(weights)
        self.data_yaml = Path(data_yaml)
        self.output_dir = Path(output_dir) if output_dir else self.data_yaml.parent / "hybrid_validation"
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.max_images = max_images
        self.mask_size = mask_size
        self.iou_thresholds = tuple(float(value) for value in iou_thresholds)
        self.device = device
        self.seed = seed

    def run(self, split: str = "valid") -> dict[str, Any]:
        from ultralytics import YOLO

        data_cfg = read_yaml(self.data_yaml)
        root, splits, names = resolve_dataset_splits(self.data_yaml.parent, data_cfg)
        if split not in splits:
            split = "valid" if "valid" in splits else next(iter(splits))
        image_dir, label_dir = splits[split]
        available_images = [
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        ]
        image_paths = select_evaluation_images(
            available_images, self.max_images, seed=self.seed
        )

        model = YOLO(str(self.weights))
        model_names = dict(getattr(model, "names", {}) or {})
        family_names = {key: value for key, value in TIER1_FAMILIES.items()}
        fine_names = {key: value for key, value in UNIFIED_CLASSES.items()}

        thresholds = self.iou_thresholds
        stats: dict[float, dict[str, Any]] = {}
        for threshold in thresholds:
            stats[threshold] = {
                "tp_family": Counter(),
                "fp_family": Counter(),
                "fn_family": Counter(),
                "tp_fine": Counter(),
                "fp_fine": Counter(),
                "fn_fine": Counter(),
                "matched": 0,
                "family_correct": 0,
                "fine_correct": 0,
                "cross_family": 0,
                "confusion_family": defaultdict(Counter),
                "confusion_fine": defaultdict(Counter),
            }

        n_images = 0
        n_gt = 0
        n_pred = 0
        images_with_gt = 0
        images_with_pred = 0
        started = time.time()

        for image_path in image_paths:
            image = imread_any(image_path)
            if image is None:
                continue
            n_images += 1
            height, width = image.shape[:2]
            scale = min(1.0, float(self.mask_size) / max(height, width)) if self.mask_size else 1.0
            mask_w = max(1, int(round(width * scale)))
            mask_h = max(1, int(round(height * scale)))

            gt_classes, gt_masks = self._load_gt_masks(label_dir / f"{image_path.stem}.txt", mask_w, mask_h)
            pred_classes, pred_masks = self._predict_masks(model, image_path, width, height, mask_w, mask_h)
            n_gt += len(gt_classes)
            n_pred += len(pred_classes)
            if gt_classes:
                images_with_gt += 1
            if pred_classes:
                images_with_pred += 1
            if not gt_classes and not pred_classes:
                continue

            iou_matrix = self._iou_matrix(pred_masks, gt_masks)
            for threshold in thresholds:
                bucket = stats[threshold]
                matches = greedy_match(iou_matrix, threshold)
                matched_pred = {pred_index for pred_index, _ in matches}
                matched_gt = {gt_index for _, gt_index in matches}

                for pred_index, gt_index in matches:
                    pred_fine = int(pred_classes[pred_index])
                    gt_fine = int(gt_classes[gt_index])
                    pred_family = CLASS_TO_FAMILY.get(pred_fine)
                    gt_family = CLASS_TO_FAMILY.get(gt_fine)
                    if pred_family is None or gt_family is None:
                        continue
                    bucket["matched"] += 1
                    if pred_family == gt_family:
                        bucket["tp_family"][pred_family] += 1
                        bucket["family_correct"] += 1
                    else:
                        bucket["fp_family"][pred_family] += 1
                        bucket["fn_family"][gt_family] += 1
                        bucket["cross_family"] += 1
                    if pred_fine == gt_fine:
                        bucket["tp_fine"][pred_fine] += 1
                        bucket["fine_correct"] += 1
                    else:
                        bucket["fp_fine"][pred_fine] += 1
                        bucket["fn_fine"][gt_fine] += 1
                    bucket["confusion_family"][family_names[gt_family]][family_names[pred_family]] += 1
                    bucket["confusion_fine"][fine_names.get(gt_fine, str(gt_fine))][fine_names.get(pred_fine, str(pred_fine))] += 1

                for pred_index, pred_fine in enumerate(pred_classes):
                    if pred_index in matched_pred:
                        continue
                    pred_family = CLASS_TO_FAMILY.get(int(pred_fine))
                    if pred_family is None:
                        continue
                    bucket["fp_family"][pred_family] += 1
                    bucket["fp_fine"][int(pred_fine)] += 1
                    bucket["confusion_family"]["__unmatched__"][family_names[pred_family]] += 1
                    bucket["confusion_fine"]["__unmatched__"][fine_names.get(int(pred_fine), str(pred_fine))] += 1

                for gt_index, gt_fine in enumerate(gt_classes):
                    if gt_index in matched_gt:
                        continue
                    gt_family = CLASS_TO_FAMILY.get(int(gt_fine))
                    if gt_family is None:
                        continue
                    bucket["fn_family"][gt_family] += 1
                    bucket["fn_fine"][int(gt_fine)] += 1
                    bucket["confusion_family"][family_names[gt_family]]["__unmatched__"] += 1
                    bucket["confusion_fine"][fine_names.get(int(gt_fine), str(gt_fine))]["__unmatched__"] += 1

        per_threshold: dict[str, Any] = {}
        for threshold in thresholds:
            bucket = stats[threshold]
            per_family: dict[str, Any] = {}
            for family_id, family_name in family_names.items():
                tp = int(bucket["tp_family"][family_id])
                fp = int(bucket["fp_family"][family_id])
                fn = int(bucket["fn_family"][family_id])
                per_family[family_name] = {"tp": tp, "fp": fp, "fn": fn, **_prf(tp, fp, fn)}
            per_fine: dict[str, Any] = {}
            for fine_id, fine_name in fine_names.items():
                tp = int(bucket["tp_fine"][fine_id])
                fp = int(bucket["fp_fine"][fine_id])
                fn = int(bucket["fn_fine"][fine_id])
                per_fine[fine_name] = {"tp": tp, "fp": fp, "fn": fn, **_prf(tp, fp, fn)}

            active_families = [value for value in per_family.values() if (value["tp"] + value["fp"] + value["fn"]) > 0]
            macro_f1 = sum(value["f1"] for value in active_families) / len(active_families) if active_families else 0.0
            total_tp = sum(value["tp"] for value in per_family.values())
            total_fp = sum(value["fp"] for value in per_family.values())
            total_fn = sum(value["fn"] for value in per_family.values())
            micro = _prf(total_tp, total_fp, total_fn)
            matched = int(bucket["matched"])
            per_threshold[f"{threshold:.2f}"] = {
                "iou_threshold": threshold,
                "per_family": per_family,
                "per_fine": per_fine,
                "macro_f1": round(macro_f1, 6),
                "micro": micro,
                "matched_instances": matched,
                "family_accuracy": round(bucket["family_correct"] / matched, 6) if matched else 0.0,
                "fine_accuracy": round(bucket["fine_correct"] / matched, 6) if matched else 0.0,
                "cross_family_rate": round(bucket["cross_family"] / matched, 6) if matched else 0.0,
                "confusion_family": {
                    gt: dict(preds) for gt, preds in bucket["confusion_family"].items()
                },
                "confusion_fine": {
                    gt: dict(preds) for gt, preds in bucket["confusion_fine"].items()
                },
            }

        summary_key = "0.50" if "0.50" in per_threshold else next(iter(per_threshold))
        return {
            "weights": str(self.weights),
            "data_yaml": str(self.data_yaml),
            "split": split,
            "n_images": n_images,
            "n_images_available": len(available_images),
            "n_images_selected": len(image_paths),
            "sampling": (
                "seeded_random"
                if self.max_images is not None and len(image_paths) < len(available_images)
                else "full"
            ),
            "seed": self.seed,
            "n_gt_instances": n_gt,
            "n_pred_instances": n_pred,
            "images_with_gt": images_with_gt,
            "images_with_pred": images_with_pred,
            "iou_thresholds": list(thresholds),
            "per_threshold": per_threshold,
            "summary_at_0_5": per_threshold[summary_key],
            "elapsed_sec": round(time.time() - started, 3),
        }

    @staticmethod
    def _load_gt_masks(label_path: Path, mask_w: int, mask_h: int) -> tuple[list[int], list[np.ndarray]]:
        classes: list[int] = []
        masks: list[np.ndarray] = []
        if not label_path.is_file():
            return classes, masks
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parsed = parse_yolo_line(line)
            if parsed is None:
                continue
            class_id, coords = parsed
            if class_id not in CLASS_TO_FAMILY:
                continue
            if len(coords) == 4:
                cx, cy, bw, bh = coords
                coords = bbox_xywh_to_polygon(cx, cy, bw, bh)
            if len(coords) < 6 or len(coords) % 2 != 0:
                continue
            points = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
            points[:, 0] = np.clip(points[:, 0] * mask_w, 0, mask_w - 1)
            points[:, 1] = np.clip(points[:, 1] * mask_h, 0, mask_h - 1)
            mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
            cv2.fillPoly(mask, [points.astype(np.int32)], 1)
            if int(mask.sum()) == 0:
                continue
            classes.append(int(class_id))
            masks.append(mask)
        return classes, masks

    def _predict_masks(
        self,
        model: Any,
        image_path: Path,
        width: int,
        height: int,
        mask_w: int,
        mask_h: int,
    ) -> tuple[list[int], list[np.ndarray]]:
        results = model.predict(
            source=str(image_path),
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            retina_masks=True,
            device=self.device,
            verbose=False,
        )
        if not results:
            return [], []
        result = results[0]
        if result.masks is None or result.boxes is None or len(result.boxes) == 0:
            return [], []
        masks = result.masks.data.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        order = np.argsort(-confs)
        output_classes: list[int] = []
        output_masks: list[np.ndarray] = []
        for index in order:
            mask = masks[index]
            if mask.shape != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            if (height, width) != (mask_h, mask_w):
                mask = cv2.resize(mask, (mask_w, mask_h), interpolation=cv2.INTER_NEAREST)
            binary = (mask > 0.5).astype(np.uint8)
            if int(binary.sum()) == 0:
                continue
            output_classes.append(int(classes[index]))
            output_masks.append(binary)
        return output_classes, output_masks

    @staticmethod
    def _iou_matrix(pred_masks: list[np.ndarray], gt_masks: list[np.ndarray]) -> np.ndarray:
        if not pred_masks or not gt_masks:
            return np.zeros((len(pred_masks), len(gt_masks)), dtype=np.float32)
        pred = np.stack([mask.reshape(-1) for mask in pred_masks]).astype(np.float32)
        gt = np.stack([mask.reshape(-1) for mask in gt_masks]).astype(np.float32)
        intersection = pred @ gt.T
        pred_area = pred.sum(axis=1)
        gt_area = gt.sum(axis=1)
        union = pred_area[:, None] + gt_area[None, :] - intersection
        return (intersection / np.maximum(union, 1e-6)).astype(np.float32)


# ---------------------------------------------------------------------------
# 9. Hybrid gate, runner, and report
# ---------------------------------------------------------------------------


@dataclass
class HybridGateConfig:
    """Starting thresholds. Calibrate them on your first real run.

    These are deliberately modest: they are a regression gate, not a claim of
    production accuracy. Tighten after you have a stable baseline.
    """

    min_tier1_macro_f1: float = 0.60
    min_tier1_recall: dict[str, float] = field(
        default_factory=lambda: {
            "contamination": 0.70,
            "surface_degradation": 0.65,
            "moisture": 0.65,
        }
    )
    min_tier2_seg_map50_95: float = 0.30
    min_tier2_per_class_seg_map50_95: float = 0.20
    max_cross_family_rate: float = 0.25
    require_all_classes_in_valid: bool = False
    strict_leakage: bool = False


def evaluate_hybrid_gate(
    data_report: dict[str, Any],
    fine_report: dict[str, Any] | None,
    family_report: dict[str, Any] | None,
    config: HybridGateConfig | None = None,
) -> dict[str, Any]:
    config = config or HybridGateConfig()
    failures: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if not data_report.get("passed", False):
        failures.append(
            {
                "code": "gate.data_audit_failed",
                "message": "Tier 1 data audit có lỗi nghiêm trọng.",
                "value": data_report.get("counts_by_severity", {}),
                "threshold": "0 errors",
            }
        )

    if fine_report is None:
        warnings.append(
            {
                "code": "gate.model_validation_skipped",
                "message": "Không có weights hoặc validation model bị lỗi; chỉ chạy data audit.",
            }
        )
    else:
        seg_map = float(fine_report.get("seg_map50_95", 0.0))
        if seg_map < config.min_tier2_seg_map50_95:
            failures.append(
                {
                    "code": "gate.tier2_seg_map_low",
                    "message": "Tier 2 mask mAP50-95 thấp hơn ngưỡng.",
                    "value": seg_map,
                    "threshold": config.min_tier2_seg_map50_95,
                }
            )
        per_class = fine_report.get("per_class_seg_map50_95", {})
        per_class_normalized = {
            normalize_class_name(name): float(value) for name, value in per_class.items()
        }
        valid_counts = data_report.get("splits", {}).get("valid", {}).get("class_instances", {})
        for class_id, class_name in UNIFIED_CLASSES.items():
            val_count = int(valid_counts.get(str(class_id), 0))
            map_value = float(per_class_normalized.get(normalize_class_name(class_name), 0.0))
            if val_count == 0:
                message = {
                    "code": "gate.tier2_class_not_in_valid",
                    "message": f"Lớp {class_name} không có instance trong valid.",
                }
                if config.require_all_classes_in_valid:
                    failures.append(message)
                else:
                    warnings.append(message)
                continue
            if map_value < config.min_tier2_per_class_seg_map50_95:
                failures.append(
                    {
                        "code": "gate.tier2_per_class_map_low",
                        "message": f"Tier 2 mask mAP50-95 của {class_name} thấp hơn ngưỡng.",
                        "value": map_value,
                        "threshold": config.min_tier2_per_class_seg_map50_95,
                    }
                )

    if family_report is None:
        if fine_report is not None:
            warnings.append(
                {
                    "code": "gate.family_validation_skipped",
                    "message": "Không chạy được family-level evaluator.",
                }
            )
    else:
        summary = family_report.get("summary_at_0_5", {})
        if family_report.get("sampling", "full") != "full":
            warnings.append(
                {
                    "code": "gate.tier1_sampled",
                    "message": (
                        f"Tier 1 chỉ đánh giá {family_report.get('n_images_selected')}/"
                        f"{family_report.get('n_images_available')} ảnh "
                        f"(seeded random, seed={family_report.get('seed')}); "
                        "kết quả không phải full valid."
                    ),
                }
            )
        macro_f1 = float(summary.get("macro_f1", 0.0))
        if macro_f1 < config.min_tier1_macro_f1:
            failures.append(
                {
                    "code": "gate.tier1_macro_f1_low",
                    "message": "Tier 1 family macro-F1 thấp hơn ngưỡng.",
                    "value": macro_f1,
                    "threshold": config.min_tier1_macro_f1,
                }
            )
        per_family = summary.get("per_family", {})
        for family_name, threshold in config.min_tier1_recall.items():
            family_stats = per_family.get(family_name, {})
            support = int(family_stats.get("tp", 0)) + int(family_stats.get("fn", 0))
            if support == 0:
                # No ground truth for this family in the evaluated sample
                # (full valid, or the seeded subset chosen above).
                # Enforcing a recall threshold would fail on an empty set.
                warnings.append(
                    {
                        "code": "gate.tier1_family_not_in_valid",
                        "message": f"Family {family_name} không có GT trong mẫu đánh giá Tier 1; bỏ qua ngưỡng recall.",
                    }
                )
                continue
            recall = float(family_stats.get("recall", 0.0))
            if recall < threshold:
                failures.append(
                    {
                        "code": "gate.tier1_recall_low",
                        "message": f"Tier 1 recall của {family_name} thấp hơn ngưỡng.",
                        "value": recall,
                        "threshold": threshold,
                    }
                )
        cross_rate = float(summary.get("cross_family_rate", 0.0))
        if cross_rate > config.max_cross_family_rate:
            failures.append(
                {
                    "code": "gate.cross_family_rate_high",
                    "message": "Tỷ lệ dự đoán đúng object nhưng sai family quá cao.",
                    "value": cross_rate,
                    "threshold": config.max_cross_family_rate,
                }
            )

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "warnings": warnings,
        "config": {
            "min_tier1_macro_f1": config.min_tier1_macro_f1,
            "min_tier1_recall": config.min_tier1_recall,
            "min_tier2_seg_map50_95": config.min_tier2_seg_map50_95,
            "min_tier2_per_class_seg_map50_95": config.min_tier2_per_class_seg_map50_95,
            "max_cross_family_rate": config.max_cross_family_rate,
            "require_all_classes_in_valid": config.require_all_classes_in_valid,
            "strict_leakage": config.strict_leakage,
        },
    }


class HybridValidationRunner:
    """Run both validation tiers and write a JSON + Markdown report."""

    def __init__(
        self,
        weights: str | Path | None,
        data_yaml: str | Path,
        output_dir: str | Path | None = None,
        *,
        taxonomy: HybridTaxonomy | None = None,
        gate_config: HybridGateConfig | None = None,
        fine_kwargs: dict[str, Any] | None = None,
        family_kwargs: dict[str, Any] | None = None,
        data_config: DatasetAuditConfig | None = None,
        run_data_audit: bool = True,
        device: str | int | None = None,
    ) -> None:
        self.weights = Path(weights) if weights else None
        self.data_yaml = Path(data_yaml)
        self.output_dir = ensure_dir(output_dir or self.data_yaml.parent / "hybrid_validation")
        self.taxonomy = taxonomy or HybridTaxonomy()
        self.gate_config = gate_config or HybridGateConfig()
        self.device = resolve_device(device)
        # Explicit device first so both validators run on the same accelerator;
        # an explicit kwarg from the caller still wins.
        self.fine_kwargs = {"device": self.device, **(fine_kwargs or {})}
        self.family_kwargs = {"device": self.device, **(family_kwargs or {})}
        self.data_config = data_config or DatasetAuditConfig(
            strict_leakage=self.gate_config.strict_leakage
        )
        self.run_data_audit = run_data_audit

    def run_all(self) -> dict[str, Any]:
        data_report: dict[str, Any]
        if self.run_data_audit:
            data_report = DatasetAuditor(
                self.data_yaml.parent,
                taxonomy=self.taxonomy,
                config=self.data_config,
            ).audit()
        else:
            data_report = {"passed": True, "skipped": True, "splits": {}, "totals": {}, "issues": []}

        fine_report: dict[str, Any] | None = None
        family_report: dict[str, Any] | None = None
        model_errors: list[str] = []
        if self.weights is not None:
            if not self.weights.exists():
                model_errors.append(f"Không tìm thấy weights: {self.weights}")
            else:
                try:
                    fine_report = FineClassValidator(
                        self.weights,
                        self.data_yaml,
                        self.output_dir,
                        **self.fine_kwargs,
                    ).run()
                except Exception as exc:
                    model_errors.append(f"FineClassValidator: {exc}")
                try:
                    family_report = FamilyLevelEvaluator(
                        self.weights,
                        self.data_yaml,
                        self.output_dir,
                        **self.family_kwargs,
                    ).run()
                except Exception as exc:
                    model_errors.append(f"FamilyLevelEvaluator: {exc}")

        gate = evaluate_hybrid_gate(data_report, fine_report, family_report, self.gate_config)
        if model_errors:
            gate["failures"].extend(
                {"code": "gate.model_error", "message": message} for message in model_errors
            )
        if self.weights is not None:
            if fine_report is None:
                gate["failures"].append(
                    {
                        "code": "gate.tier2_validation_missing",
                        "message": "Có weights nhưng Tier 2 validation không chạy được.",
                    }
                )
            if family_report is None:
                gate["failures"].append(
                    {
                        "code": "gate.tier1_validation_missing",
                        "message": "Có weights nhưng Tier 1 family validation không chạy được.",
                    }
                )
        gate["passed"] = len(gate["failures"]) == 0

        report = {
            "schema_version": "1.0",
            "generated_at": now_iso(),
            "taxonomy": self.taxonomy.to_dict(),
            "data": data_report,
            "model": {
                "weights": str(self.weights) if self.weights else None,
                "data_yaml": str(self.data_yaml),
                "fine": fine_report,
                "family": family_report,
                "errors": model_errors,
            },
            "gate": gate,
        }

        json_path = self.output_dir / "hybrid_validation_report.json"
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        markdown_path = self.output_dir / "hybrid_validation_report.md"
        markdown_path.write_text(format_hybrid_report_markdown(report), encoding="utf-8")

        print(f"\n[{'✓' if gate['passed'] else '!'}] HYBRID 2-TIER GATE: "
              f"{'PASS' if gate['passed'] else 'FAIL'}")
        if gate["failures"]:
            for failure in gate["failures"]:
                print(f"    - {failure['code']}: {failure['message']} "
                      f"(value={failure.get('value')}, threshold={failure.get('threshold')})")
        print(f"    Report: {json_path}")
        print(f"    Report: {markdown_path}")
        return report


def format_hybrid_report_markdown(report: dict[str, Any]) -> str:
    gate = report.get("gate", {})
    data = report.get("data", {})
    model = report.get("model", {})
    fine = model.get("fine")
    family = model.get("family")
    lines = [
        "# Hybrid 2-Tier Validation Report",
        "",
        f"- Generated: `{report.get('generated_at')}`",
        f"- Weights: `{model.get('weights')}`",
        f"- Data: `{model.get('data_yaml')}`",
        f"- Gate: **{'PASS' if gate.get('passed') else 'FAIL'}**",
        "",
        "## Tier 1 — data audit",
        "",
        f"- Passed: **{data.get('passed')}**",
        f"- Images: {data.get('totals', {}).get('images', 0)}",
        f"- Instances: {data.get('totals', {}).get('instances', 0)}",
        f"- Issues: {data.get('counts_by_severity', {})}",
        "",
    ]

    if fine:
        lines += [
            "## Tier 2 — fine-class mask metrics (Ultralytics)",
            "",
            f"- Mask mAP50-95: **{fine.get('seg_map50_95', 0):.4f}**",
            f"- Mask mAP50: {fine.get('seg_map50', 0):.4f}",
            f"- Mask mAP75: {fine.get('seg_map75', 0):.4f}",
            f"- Box mAP50-95: {fine.get('box_map50_95', 0):.4f}",
            f"- Classes with GT: {', '.join(fine.get('classes_present') or []) or '—'}",
            f"- Classes without GT: {', '.join(fine.get('classes_absent') or []) or '—'}",
            f"- Mask mAP50-95 (full contract, absent = 0): "
            f"{fine.get('seg_map50_95_all_classes', 0):.4f}",
            "",
            "| Class | Mask mAP50-95 |",
            "|---|---:|",
        ]
        for class_name, value in fine.get("per_class_seg_map50_95", {}).items():
            lines.append(f"| {class_name} | {value:.4f} |")
        lines.append("")

    if family:
        summary = family.get("summary_at_0_5", {})
        n_selected = family.get("n_images_selected", family.get("n_images", 0))
        n_available = family.get("n_images_available", n_selected)
        lines += [
            "## Tier 1 — family-level instance metrics @ IoU 0.5",
            "",
            f"- Images: {family.get('n_images', 0)} processed, {n_selected}/{n_available} selected "
            f"(sampling: {family.get('sampling', 'unknown')}, seed: {family.get('seed', '—')})",
            f"- GT / predicted instances: {family.get('n_gt_instances', 0)} / {family.get('n_pred_instances', 0)}",
            f"- Macro-F1: **{summary.get('macro_f1', 0):.4f}**",
            f"- Micro precision/recall/F1: {summary.get('micro', {})}",
            f"- Matched instances: {summary.get('matched_instances', 0)}",
            f"- Family accuracy: {summary.get('family_accuracy', 0):.4f}",
            f"- Fine accuracy: {summary.get('fine_accuracy', 0):.4f}",
            f"- Cross-family rate: **{summary.get('cross_family_rate', 0):.4f}**",
            "- Accuracy and cross-family rate are computed over matched instances only; "
            "unmatched GT counts as FN, not as a family error.",
            "",
            "| Family | Support | TP | FP | FN | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for family_name, metrics in summary.get("per_family", {}).items():
            support = int(metrics["tp"]) + int(metrics["fn"])
            lines.append(
                f"| {family_name} | {support} | {metrics['tp']} | {metrics['fp']} | {metrics['fn']} | "
                f"{metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} |"
            )
        lines.append("")

    lines += ["## Gate failures", ""]
    if gate.get("failures"):
        lines += ["| Code | Message | Value | Threshold |", "|---|---|---|---|"]
        for failure in gate["failures"]:
            lines.append(
                f"| {failure.get('code')} | {failure.get('message')} | "
                f"{failure.get('value')} | {failure.get('threshold')} |"
            )
    else:
        lines.append("Không có failure.")
    lines += ["", "## Warnings", ""]
    if gate.get("warnings"):
        for warning in gate["warnings"]:
            lines.append(f"- `{warning.get('code')}`: {warning.get('message')}")
    else:
        lines.append("Không có warning.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 10. Training / export integration
# ---------------------------------------------------------------------------


def train_with_hybrid_gate(
    data_yaml_path: str | Path,
    *,
    model_weights: str = "yolo11m-seg.pt",
    epochs: int = 120,
    imgsz: int = 640,
    batch_size: int = 16,
    resume_checkpoint: str | None = None,
    download_best_pt_when_done: bool = False,
    run_validation: bool = True,
    gate_config: HybridGateConfig | None = None,
    data_config: DatasetAuditConfig | None = None,
    val_max_images: int | None = None,
    output_dir: str | Path | None = None,
    device: str | int | None = None,
) -> tuple[Any, Path, dict[str, Any] | None]:
    """Train with the legacy recipe, then run the hybrid gate on best.pt."""
    legacy = get_legacy_pipeline(required=True)
    resolved_device = resolve_device(device)
    print(f"[i] Device: {resolved_device} | {json.dumps(gpu_report(), ensure_ascii=False)}")
    train_kwargs: dict[str, Any] = {
        "data_yaml_path": Path(data_yaml_path),
        "model_weights": model_weights,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch_size": batch_size,
        "resume_checkpoint": resume_checkpoint,
        "download_best_pt_when_done": download_best_pt_when_done,
    }
    if "device" in inspect.signature(legacy.train_cargo_hold_model).parameters:
        train_kwargs["device"] = resolved_device
    else:
        # Old pipeline copy: Ultralytics still auto-selects GPU, but say so
        # instead of failing on an unexpected keyword.
        print("[!] cargo_hold_yolo_colab_pipeline.py chưa có tham số device; dùng bản đã vá để ép GPU.")
    results, best_pt = legacy.train_cargo_hold_model(**train_kwargs)
    report = None
    if run_validation:
        report = HybridValidationRunner(
            weights=best_pt,
            data_yaml=data_yaml_path,
            output_dir=output_dir or Path(best_pt).parent / "hybrid_validation",
            gate_config=gate_config,
            data_config=data_config,
            family_kwargs={"max_images": val_max_images},
            device=resolved_device,
        ).run_all()
    return results, best_pt, report


def evaluate_weights_with_hybrid_gate(
    weights: str | Path,
    data_yaml: str | Path,
    *,
    output_dir: str | Path | None = None,
    gate_config: HybridGateConfig | None = None,
    data_config: DatasetAuditConfig | None = None,
    val_max_images: int | None = None,
    plots: bool = False,
    device: str | int | None = None,
) -> dict[str, Any]:
    return HybridValidationRunner(
        weights=weights,
        data_yaml=data_yaml,
        output_dir=output_dir,
        gate_config=gate_config,
        data_config=data_config,
        fine_kwargs={"plots": plots},
        family_kwargs={"max_images": val_max_images},
        device=device,
    ).run_all()


def export_onnx_if_gate_passes(
    weights: str | Path,
    data_yaml: str | Path,
    *,
    output_dir: str | Path | None = None,
    gate_config: HybridGateConfig | None = None,
    data_config: DatasetAuditConfig | None = None,
    val_max_images: int | None = None,
    **export_kwargs: Any,
) -> dict[str, str]:
    """Refuse to export a model that does not pass the hybrid gate."""
    report = evaluate_weights_with_hybrid_gate(
        weights,
        data_yaml,
        output_dir=output_dir,
        gate_config=gate_config,
        data_config=data_config,
        val_max_images=val_max_images,
    )
    if not report["gate"]["passed"]:
        raise RuntimeError(
            "Hybrid gate FAILED; không export ONNX. "
            f"Xem {Path(output_dir or Path(data_yaml).parent / 'hybrid_validation') / 'hybrid_validation_report.md'}"
        )
    legacy = get_legacy_pipeline(required=True)
    return legacy.export_model_to_onnx_preserving_best_pt(weights, **export_kwargs)


# ---------------------------------------------------------------------------
# 11. Production helper: family summary for FastAPI / UI
# ---------------------------------------------------------------------------


def summarize_detections_by_family(
    detections: Sequence[dict[str, Any]],
    *,
    area_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Collapse fine-class detections into Tier 1 families for reporting/UI.

    `area_thresholds` are percentages of the image. They are starting points,
    not universal safety limits; calibrate with the inspection team.
    """
    area_thresholds = {
        "contamination": 1.0,
        "moisture": 1.0,
        "surface_degradation": 5.0,
        **(area_thresholds or {}),
    }
    summary: dict[str, Any] = {
        family_name: {
            "family_id": family_id,
            "label_vi": TIER1_LABELS_VI[family_id],
            "count": 0,
            "total_area_percentage": 0.0,
            "max_confidence": 0.0,
            "fine_classes": {},
            "action": FAMILY_ACTIONS.get(family_name, "REVIEW"),
        }
        for family_id, family_name in TIER1_FAMILIES.items()
    }

    for detection in detections:
        class_id = int(detection.get("class_id", -1))
        family_id = CLASS_TO_FAMILY.get(class_id)
        if family_id is None:
            continue
        family_name = TIER1_FAMILIES[family_id]
        bucket = summary[family_name]
        bucket["count"] += 1
        bucket["total_area_percentage"] = round(
            bucket["total_area_percentage"] + float(detection.get("area_percentage", 0.0)), 3
        )
        bucket["max_confidence"] = max(bucket["max_confidence"], float(detection.get("confidence", 0.0)))
        fine_name = UNIFIED_CLASSES.get(class_id, str(class_id))
        bucket["fine_classes"][fine_name] = bucket["fine_classes"].get(fine_name, 0) + 1

    reasons: list[str] = []
    status = "PASSED"
    if summary["contamination"]["total_area_percentage"] >= area_thresholds["contamination"]:
        status = "CLEANING_REQUIRED"
        reasons.append(
            f"contamination area {summary['contamination']['total_area_percentage']:.2f}% "
            f">= {area_thresholds['contamination']}%"
        )
    elif summary["moisture"]["total_area_percentage"] >= area_thresholds["moisture"]:
        status = "DRYING_REQUIRED"
        reasons.append(
            f"moisture area {summary['moisture']['total_area_percentage']:.2f}% "
            f">= {area_thresholds['moisture']}%"
        )
    elif summary["surface_degradation"]["total_area_percentage"] >= area_thresholds["surface_degradation"]:
        status = "REPAIR_ASSESSMENT"
        reasons.append(
            f"surface_degradation area {summary['surface_degradation']['total_area_percentage']:.2f}% "
            f">= {area_thresholds['surface_degradation']}%"
        )
    if not reasons:
        reasons.append("Không vượt ngưỡng diện tích nào.")

    return {
        "status": status,
        "reasons": reasons,
        "families": summary,
    }


# ---------------------------------------------------------------------------
# 12. CLI
# ---------------------------------------------------------------------------


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cargo Hold Hybrid 2-Tier upgrade for YOLO11m-seg",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    taxonomy_parser = subparsers.add_parser("taxonomy", help="In bảng map Tier 1 / Tier 2")
    taxonomy_parser.set_defaults(func=lambda _args: print_taxonomy())

    download_parser = subparsers.add_parser("download-expansion", help="Tải expansion pack")
    download_parser.add_argument("--dest", required=True)
    download_parser.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY", ""))
    download_parser.add_argument("--no-roboflow", action="store_true")
    download_parser.add_argument("--no-kaggle", action="store_true")
    download_parser.add_argument("--force", action="store_true")
    download_parser.add_argument("--dry-run", action="store_true")

    audit_parser = subparsers.add_parser("audit", help="Chạy Tier 1 data audit")
    audit_parser.add_argument("--dataset", required=True)
    audit_parser.add_argument("--output", default=None)
    audit_parser.add_argument(
        "--strict",
        action="store_true",
        help="thiếu lớp trong train/valid là error (dùng trước khi train đủ lớp)",
    )

    merge_parser = subparsers.add_parser("merge", help="Merge nhiều source thành dataset fine-class")
    merge_parser.add_argument("--sources", nargs="+", required=True)
    merge_parser.add_argument("--output", required=True)
    merge_parser.add_argument("--no-dedupe", action="store_true")
    merge_parser.add_argument("--no-box-to-polygon", action="store_true")
    merge_parser.add_argument("--clahe", action="store_true")
    merge_parser.add_argument("--regroup", choices=["grouped"], default="grouped")
    merge_parser.add_argument("--no-regroup", action="store_true")
    merge_parser.add_argument("--max-images-per-source", type=int, default=4000)

    evaluate_parser = subparsers.add_parser("evaluate", help="Chạy hybrid gate trên weights có sẵn")
    evaluate_parser.add_argument("--weights", required=True)
    evaluate_parser.add_argument("--data", required=True)
    evaluate_parser.add_argument("--output", default=None)
    evaluate_parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="giới hạn số ảnh Tier 1 (mẫu ngẫu nhiên có seed); mặc định: toàn bộ valid",
    )
    evaluate_parser.add_argument(
        "--device", default=None, help="cpu | 0 | ... (mặc định: GPU 0 nếu có, ngược lại cpu)"
    )

    train_parser = subparsers.add_parser("train", help="Train rồi chạy hybrid gate")
    train_parser.add_argument("--data", required=True)
    train_parser.add_argument("--weights", default="yolo11m-seg.pt")
    train_parser.add_argument("--epochs", type=int, default=120)
    train_parser.add_argument("--imgsz", type=int, default=640)
    train_parser.add_argument("--batch", type=int, default=16)
    train_parser.add_argument("--no-validation", action="store_true")
    train_parser.add_argument(
        "--device", default=None, help="cpu | 0 | ... (mặc định: GPU 0 nếu có, ngược lại cpu)"
    )

    subparsers.add_parser("gpu", help="In thông tin torch/CUDA và device sẽ dùng")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)
    if args.command == "taxonomy":
        print_taxonomy()
        return 0
    if args.command == "download-expansion":
        download_expansion_pack(
            args.dest,
            roboflow_api_key=args.api_key,
            include_roboflow=not args.no_roboflow,
            include_kaggle=not args.no_kaggle,
            force=args.force,
            dry_run=args.dry_run,
        )
        return 0
    if args.command == "audit":
        config = DatasetAuditConfig(require_all_classes=True) if args.strict else None
        report = DatasetAuditor(args.dataset, config=config).audit()
        output_dir = ensure_dir(args.output or Path(args.dataset) / "hybrid_validation")
        with open(output_dir / "data_audit.json", "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        (output_dir / "data_audit.md").write_text(format_data_audit_markdown(report), encoding="utf-8")
        print(f"[{'✓' if report['passed'] else '!'}] Data audit: {'PASS' if report['passed'] else 'FAIL'}")
        print(f"    {output_dir / 'data_audit.md'}")
        return 0 if report["passed"] else 1
    if args.command == "merge":
        manifest = merge_sources_v2(
            [SourceSpec(path=Path(source), name=safe_name(Path(source).name)) for source in args.sources],
            args.output,
            dedupe=not args.no_dedupe,
            convert_boxes_to_polygons=not args.no_box_to_polygon,
            apply_clahe=args.clahe,
            max_images_per_source=args.max_images_per_source,
            regroup=None if args.no_regroup else args.regroup,
        )
        print(json.dumps(manifest.get("totals", {}), ensure_ascii=False, indent=2))
        return 0
    if args.command == "evaluate":
        report = evaluate_weights_with_hybrid_gate(
            args.weights,
            args.data,
            output_dir=args.output,
            val_max_images=args.max_images,
            device=parse_device(args.device),
        )
        return 0 if report["gate"]["passed"] else 1
    if args.command == "gpu":
        print(json.dumps(gpu_report(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "train":
        _results, best_pt, report = train_with_hybrid_gate(
            args.data,
            model_weights=args.weights,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch_size=args.batch,
            run_validation=not args.no_validation,
            device=parse_device(args.device),
        )
        print(f"[+] best.pt: {best_pt}")
        return 0 if (report is None or report["gate"]["passed"]) else 1
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
