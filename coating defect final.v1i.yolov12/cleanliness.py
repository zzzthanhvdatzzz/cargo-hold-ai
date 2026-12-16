"""Hold cleanliness taxonomy, geometry helpers and decision-support rules.

The system supports a human surveyor; it never certifies a hold as clean.
Rules follow the usual "grain clean" expectation used by P&I clubs and
charter parties: the hold must be swept, washed and dry, free of previous
cargo residues, loose rust scale and flaking paint. Coating condition and
rust grade are reported only as image-based estimates (IACS UR Z10.2
GOOD/FAIR/POOR wording, ISO 4628-3 Ri scale) and need on-site confirmation.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

VERSION = 'cleanliness-v2'
TARGET_STANDARD = 'Grain clean'

# Detections smaller than this share of the image are listed but not used for the verdict.
MIN_AREA_PCT = 0.02
# Contamination or moisture at or above this share of the image is rated severity 3.
LARGE_AREA_PCT = 1.0
# Coating breakdown thresholds (share of image). 20 % comes from the IACS POOR definition;
# 3 % is a system convention for "more than minor spot rusting" and can be tuned.
POOR_BREAKDOWN_PCT = 20.0
FAIR_BREAKDOWN_PCT = 3.0

GROUPS = {
    'contamination': {
        'label_vi': 'Chất bẩn, cặn hàng, vết dầu',
        'action': 'Vệ sinh lại: quét, rửa nước ngọt, tẩy dầu nếu có.',
        'blocking': True,
    },
    'moisture': {
        'label_vi': 'Ẩm ướt, đọng nước',
        'action': 'Làm khô hầm, kiểm tra nguồn rò rỉ (nắp hầm, ống, két).',
        'blocking': True,
    },
    'loose_coating': {
        'label_vi': 'Gỉ vảy, sơn bong rời',
        'action': 'Cạo bỏ gỉ vảy và sơn bong rời, quét sạch; sơn dặm nếu cần.',
        'blocking': True,
    },
    'rust': {
        'label_vi': 'Gỉ bề mặt',
        'action': 'Kiểm tra trực tiếp: gỉ bong rời phải loại bỏ; gỉ bám chắc ghi nhận theo dõi.',
        'blocking': False,
    },
    'coating_defect': {
        'label_vi': 'Hư hỏng lớp phủ khác',
        'action': 'Ghi nhận và theo dõi; xử lý nếu có vật liệu bong rời.',
        'blocking': False,
    },
    'cosmetic': {
        'label_vi': 'Lỗi hoàn thiện sơn (không ảnh hưởng vệ sinh)',
        'action': 'Chỉ ghi nhận, không ảnh hưởng kết luận vệ sinh.',
        'blocking': False,
    },
    'unknown': {
        'label_vi': 'Loại chưa có quy tắc',
        'action': 'Người kiểm tra xác định loại vết.',
        'blocking': False,
    },
}

# Class name -> (group, Vietnamese label). Keys are matched case-insensitively.
_CLASSES = {
    # Current 16-class YOLO11m-seg model (CargoHold_AI_Project/best.pt)
    'oil_marks': ('contamination', 'Vết dầu'),
    'water_marks': ('contamination', 'Vết nước, vết ố'),
    'wet_area_water': ('moisture', 'Vùng ướt, đọng nước'),
    'paint_peeling': ('loose_coating', 'Bong tróc sơn dạng mảng'),
    'paint_flaking': ('loose_coating', 'Bong vảy sơn'),
    'surface_rust': ('rust', 'Gỉ bề mặt'),
    'paint_blistering': ('coating_defect', 'Phồng rộp sơn'),
    'paint_crack': ('coating_defect', 'Nứt sơn'),
    'paint_damage': ('coating_defect', 'Hư hại lớp sơn'),
    'paint_scratches': ('coating_defect', 'Trầy xước sơn'),
    'paint_sagging': ('cosmetic', 'Chảy xệ sơn'),
    'paint_orange_peel': ('cosmetic', 'Sần da cam'),
    'paint_pinholes': ('cosmetic', 'Lỗ kim trên màng sơn'),
    'paint_solvent_pop': ('cosmetic', 'Lỗ do dung môi thoát ra'),
    'paint_dust_nibs': ('cosmetic', 'Hạt bụi nổi trên màng sơn'),
    'paint_fisheye': ('cosmetic', 'Khuyết tật mắt cá'),
    # Classes planned for the cleanliness dataset (docs/DATASET_VE_SINH_HAM.md)
    'cargo_residue': ('contamination', 'Cặn hàng cũ'),
    'debris': ('contamination', 'Rác, vật lạ'),
    'dust_dirt': ('contamination', 'Bụi, đất bẩn'),
    'loose_rust_scale': ('loose_coating', 'Gỉ vảy bong rời'),
    # Legacy 18-class Roboflow dataset
    'stain': ('contamination', 'Vết bẩn'),
    'peel_off': ('loose_coating', 'Bong tróc sơn'),
    'flaking': ('loose_coating', 'Bong vảy sơn'),
    'rust': ('rust', 'Gỉ'),
    'blistering': ('coating_defect', 'Phồng rộp sơn'),
    'crack': ('coating_defect', 'Nứt sơn'),
    'complex_crack': ('coating_defect', 'Nứt sơn phức tạp'),
    'chalking': ('coating_defect', 'Phấn hóa lớp sơn'),
    'dents': ('coating_defect', 'Móp kết cấu'),
    'bubble': ('cosmetic', 'Bọt khí'),
    'orange_peel': ('cosmetic', 'Sần da cam'),
    'pinhole': ('cosmetic', 'Lỗ kim'),
    'running': ('cosmetic', 'Chảy sơn'),
    'sagging': ('cosmetic', 'Chảy xệ sơn'),
    'wrinkle': ('cosmetic', 'Nhăn sơn'),
    'bittiness': ('cosmetic', 'Hạt sần'),
    'bleeding': ('cosmetic', 'Loang màu'),
    'cissing': ('cosmetic', 'Co màng sơn'),
}


def class_info(cls: str) -> dict:
    group, label = _CLASSES.get(str(cls).lower(), ('unknown', str(cls)))
    return {'group': group, 'label_vi': label, 'group_label': GROUPS[group]['label_vi']}


def check_model_classes(names: Iterable[str]) -> dict:
    """Reject weights that do not belong to this task (for example a COCO model)."""
    names = [str(n) for n in names]
    known = [n for n in names if n.lower() in _CLASSES]
    unknown = [n for n in names if n.lower() not in _CLASSES]
    ok = bool(names) and len(known) >= max(1, math.ceil(len(names) / 2))
    message = '' if ok else (
        'Mô hình không thuộc bài toán vệ sinh hầm hàng: '
        f'{len(unknown)}/{len(names)} lớp không nhận ra (ví dụ: {", ".join(unknown[:5])}).')
    return {'ok': ok, 'known': known, 'unknown': unknown, 'message': message}


# ---------------------------------------------------------------- geometry

def polygon_area(points: Sequence[Sequence[float]]) -> float:
    if len(points) < 3:
        return 0.0
    total = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def box_polygon(box: Sequence[float]) -> list[list[float]]:
    x1, y1, x2, y2 = box
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def detection_shape(detection: dict) -> list[list[float]]:
    polygon = detection.get('polygon')
    if isinstance(polygon, list) and len(polygon) >= 3:
        return polygon
    return box_polygon(detection['box'])


def shape_centroid(points: Sequence[Sequence[float]]) -> tuple[float, float]:
    area2 = cx = cy = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        cross = x1 * y2 - x2 * y1
        area2 += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    if abs(area2) < 1e-9:
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        return sum(xs) / len(xs), sum(ys) / len(ys)
    return cx / (3 * area2), cy / (3 * area2)


def clip_convex(subject: Sequence[Sequence[float]], clip: Sequence[Sequence[float]]) -> list[list[float]]:
    """Sutherland-Hodgman clipping of any polygon by a convex polygon (either winding)."""
    def side(a, b, p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    orientation = 1 if sum(side(clip[i], clip[(i + 1) % len(clip)], clip[(i + 2) % len(clip)])
                           for i in range(len(clip))) > 0 else -1
    output = [list(p) for p in subject]
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        source, output = output, []
        if not source:
            break
        for j, current in enumerate(source):
            previous = source[j - 1]
            cur_in = orientation * side(a, b, current) >= 0
            prev_in = orientation * side(a, b, previous) >= 0
            if cur_in != prev_in:
                dx, dy = current[0] - previous[0], current[1] - previous[1]
                ex, ey = b[0] - a[0], b[1] - a[1]
                denominator = ex * dy - ey * dx
                if abs(denominator) > 1e-12:
                    t = (ey * (previous[0] - a[0]) - ex * (previous[1] - a[1])) / denominator
                    output.append([previous[0] + t * dx, previous[1] + t * dy])
            if cur_in:
                output.append(list(current))
    return output


def union_fraction(polygons: Sequence[Sequence[Sequence[float]]], width: float, height: float,
                   max_side: int = 1024) -> float:
    """Share (0-1) of a width x height canvas covered by the union of polygons."""
    polygons = [p for p in polygons if len(p) >= 3]
    if not polygons or width <= 0 or height <= 0:
        return 0.0
    import numpy as np
    import cv2
    scale = max_side / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    canvas = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(canvas, [np.round(np.asarray(p, dtype=np.float64) * scale).astype(np.int32) for p in polygons], 1)
    return float(canvas.mean())


def simplify_polygon(points, max_points: int = 200) -> list[list[float]]:
    import numpy as np
    import cv2
    contour = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if len(contour) < 3:
        return []
    epsilon = max(0.5, 0.002 * cv2.arcLength(contour, True))
    simplified = cv2.approxPolyDP(contour, epsilon, True)
    while len(simplified) > max_points:
        epsilon *= 1.5
        simplified = cv2.approxPolyDP(contour, epsilon, True)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in simplified.reshape(-1, 2)]


# ---------------------------------------------------------------- rules

def severity(group: str, area_pct: float) -> int:
    if group in ('contamination', 'moisture'):
        return 3 if area_pct >= LARGE_AREA_PCT else 2
    if group == 'loose_coating':
        return 3
    if group in ('rust', 'coating_defect', 'unknown'):
        return 2
    return 1


def rust_grade(rust_pct: float) -> str:
    """ISO 4628-3 Ri grade from the rusted share of the image (estimate)."""
    for limit, grade in ((0, 'Ri 0'), (0.05, 'Ri 1'), (0.5, 'Ri 2'), (1, 'Ri 3'), (8, 'Ri 4')):
        if rust_pct <= limit:
            return grade
    return 'Ri 5'


def coating_condition(breakdown_pct: float) -> str:
    if breakdown_pct >= POOR_BREAKDOWN_PCT:
        return 'POOR'
    if breakdown_pct >= FAIR_BREAKDOWN_PCT:
        return 'FAIR'
    return 'GOOD'


def annotate(detection: dict, width: float, height: float) -> dict:
    """Add group, label, area and severity to one raw detection in place."""
    info = class_info(detection['cls'])
    shape = detection_shape(detection)
    area_pct = 100 * polygon_area(shape) / (width * height) if width and height else 0.0
    detection.update(label_vi=info['label_vi'], group=info['group'], group_label=info['group_label'],
                     areaPct=round(min(100.0, area_pct), 4),
                     area_source='mask' if shape is detection.get('polygon') else 'box',
                     severity=severity(info['group'], area_pct),
                     counted=area_pct >= MIN_AREA_PCT)
    return detection


def assess(detections: Sequence[dict], width: float, height: float) -> dict:
    groups = {}
    for key, meta in GROUPS.items():
        members = [d for d in detections if d.get('group') == key]
        counted = [d for d in members if d.get('counted', True)]
        groups[key] = {
            'label_vi': meta['label_vi'], 'action': meta['action'], 'blocking': meta['blocking'],
            'count': len(members), 'counted': len(counted),
            'coverage_pct': round(100 * union_fraction([detection_shape(d) for d in counted], width, height), 3),
        }
    blocking = [k for k, g in groups.items() if g['blocking'] and g['counted']]
    review = [k for k in ('rust', 'coating_defect', 'unknown') if groups[k]['counted']]
    if blocking:
        verdict, label = 'fail', 'CHƯA ĐẠT: cần xử lý trước khi xếp hàng'
    elif review:
        verdict, label = 'attention', 'CẦN XÁC NHẬN: người kiểm tra xem trực tiếp'
    else:
        verdict, label = 'pass', 'Chưa thấy yếu tố không đạt trong ảnh này'
    dirty = [detection_shape(d) for d in detections
             if d.get('counted', True) and d.get('group') in ('contamination', 'moisture', 'loose_coating')]
    rusty = [detection_shape(d) for d in detections
             if d.get('counted', True) and d.get('group') in ('rust', 'loose_coating')]
    breakdown = [detection_shape(d) for d in detections
                 if d.get('counted', True) and d.get('group') in ('rust', 'loose_coating', 'coating_defect')]
    rust_pct = 100 * union_fraction(rusty, width, height)
    breakdown_pct = 100 * union_fraction(breakdown, width, height)
    return {
        'version': VERSION,
        'target': TARGET_STANDARD,
        'verdict': verdict,
        'verdict_label': label,
        'actions': [groups[k]['action'] for k in blocking + review],
        'groups': groups,
        'dirty_coverage_pct': round(100 * union_fraction(dirty, width, height), 3),
        'rust_pct': round(rust_pct, 3),
        'rust_grade_estimate': rust_grade(rust_pct),
        'coating_breakdown_pct': round(breakdown_pct, 3),
        'coating_condition_estimate': coating_condition(breakdown_pct),
        'basis': ('Tỷ lệ tính trên diện tích ảnh từ mặt nạ phân đoạn (hoặc khung bao nếu không có mask). '
                  f'Bỏ qua vùng nhỏ hơn {MIN_AREA_PCT}% ảnh khi kết luận. Cấp gỉ (ISO 4628-3) và tình trạng '
                  'lớp phủ (IACS UR Z10.2) chỉ là ước lượng từ ảnh. Kết luận cuối cùng do người kiểm tra.'),
    }


def projected_areas(detections: Sequence[dict], inspected_uv: Sequence[Sequence[float]] | None,
                    face_width: float | None, face_height: float | None, grid: int = 512) -> dict | None:
    """Per-group union area in m2 from detections that carry `uv_polygon`."""
    if not inspected_uv or not face_width or not face_height:
        return None
    face_area = face_width * face_height
    inspected = polygon_area(inspected_uv) * face_area
    result = {'face_area_m2': round(face_area, 3), 'inspected_area_m2': round(inspected, 3), 'groups': {}}
    for key in GROUPS:
        shapes = [d['uv_polygon'] for d in detections
                  if d.get('group') == key and d.get('counted', True) and d.get('uv_polygon')]
        area = union_fraction(shapes, 1.0, 1.0, grid) * face_area if shapes else 0.0
        result['groups'][key] = round(area, 3)
    dirty = [d['uv_polygon'] for d in detections if d.get('uv_polygon') and d.get('counted', True)
             and d.get('group') in ('contamination', 'moisture', 'loose_coating')]
    dirty_area = union_fraction(dirty, 1.0, 1.0, grid) * face_area if dirty else 0.0
    result['dirty_area_m2'] = round(dirty_area, 3)
    result['dirty_share_of_inspected_pct'] = round(100 * dirty_area / inspected, 2) if inspected > 0 else None
    return result


def face_dimensions(hold: dict | None, face: str) -> tuple[float | None, float | None]:
    """Width (u axis) and height (v axis) in metres, same convention as the dashboard."""
    if not hold:
        return None, None
    if face == 'floor':
        pair = (hold.get('width'), hold.get('length'))
    elif face in ('fore', 'aft'):
        pair = (hold.get('width'), hold.get('height'))
    else:
        pair = (hold.get('length'), hold.get('height'))
    declared = (hold.get('faces') or {}).get(face) or {}
    width = declared.get('width') if declared.get('width') is not None else pair[0]
    height = declared.get('height') if declared.get('height') is not None else pair[1]
    return width, height
