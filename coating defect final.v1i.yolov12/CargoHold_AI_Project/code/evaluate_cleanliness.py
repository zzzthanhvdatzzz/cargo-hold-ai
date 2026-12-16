#!/usr/bin/env python3
"""Đánh giá mô hình theo bài toán vệ sinh hầm hàng trên một tập dữ liệu YOLO.

Khác với mAP của Ultralytics, script này đo ở mức ảnh, đúng cách hệ thống được dùng:
"ảnh có chất bẩn / ẩm / gỉ vảy hay không" và "ảnh có bị kết luận CHƯA ĐẠT hay không".
Nó cũng quét ngưỡng tin cậy để chọn ngưỡng cho từng nhóm theo mục tiêu recall.

Ví dụ (chạy trong thư mục chứa server.py):
    python CargoHold_AI_Project/code/evaluate_cleanliness.py \
        --model CargoHold_AI_Project/best.pt --data data.yaml --split test \
        --out CargoHold_AI_Project/cleanliness_eval

Tập dữ liệu có thể dùng tên lớp khác mô hình: nhãn và dự đoán đều được quy về nhóm
vệ sinh qua cleanliness.py. mAP chỉ tính khi tên lớp của dữ liệu và mô hình trùng nhau.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APP_DIR))
import cleanliness  # noqa: E402

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
BLOCKING = [k for k, g in cleanliness.GROUPS.items() if g['blocking']]
REPORT_GROUPS = BLOCKING + ['rust', 'coating_defect']


def load_yaml(path: Path) -> dict:
    import yaml
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def split_dirs(data_path: Path, data: dict, split: str) -> tuple[Path, Path]:
    key = {'valid': 'val'}.get(split, split)
    value = data.get(key) or data.get(split)
    if not value:
        raise SystemExit(f'Không thấy khóa "{key}" trong {data_path}')
    root = Path(data.get('path') or data_path.parent)
    if not root.is_absolute():
        root = (data_path.parent / root).resolve()
    folder = 'valid' if key == 'val' else split
    # Roboflow exports write "../test/images" although the folders sit next to data.yaml.
    candidates = [(root / value).resolve(), (data_path.parent / folder / 'images').resolve()]
    images = next((c for c in candidates if c.is_dir()), None)
    if images is None:
        raise SystemExit('Không thấy thư mục ảnh: ' + ', '.join(map(str, candidates)))
    return images, images.parent / 'labels'


def gt_groups(label_file: Path, names: list[str]) -> set[str]:
    groups = set()
    if label_file.exists():
        for line in label_file.read_text(encoding='utf-8', errors='ignore').splitlines():
            parts = line.split()
            if parts and parts[0].isdigit() and int(parts[0]) < len(names):
                groups.add(cleanliness.class_info(names[int(parts[0])])['group'])
    return groups


def metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0 if (tp + fp) and (tp + fn) else None
    specificity = tn / (tn + fp) if tn + fp else None
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'support': tp + fn,
            'precision': precision, 'recall': recall, 'f1': f1, 'specificity': specificity}


def fmt(value) -> str:
    return '—' if value is None else f'{value:.3f}'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default=str(APP_DIR / 'CargoHold_AI_Project/best.pt'))
    parser.add_argument('--data', required=True, help='data.yaml của tập cần đánh giá')
    parser.add_argument('--split', default='test', help='test | val | train (nên dùng test chưa dùng để chọn checkpoint)')
    parser.add_argument('--imgsz', type=int, default=None)
    parser.add_argument('--target-recall', type=float, default=0.8)
    parser.add_argument('--grid', default='0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5,0.6,0.7')
    parser.add_argument('--limit', type=int, default=0, help='Chỉ lấy N ảnh đầu (chạy thử)')
    parser.add_argument('--skip-map', action='store_true', help='Bỏ qua model.val (mAP)')
    parser.add_argument('--out', default=str(APP_DIR / 'CargoHold_AI_Project/cleanliness_eval'))
    args = parser.parse_args()

    from ultralytics import YOLO
    data_path = Path(args.data).resolve()
    data = load_yaml(data_path)
    data_names = data['names'] if isinstance(data['names'], list) else [data['names'][k] for k in sorted(data['names'])]
    model = YOLO(args.model)
    model_names = list(model.names.values())
    check = cleanliness.check_model_classes(model_names)
    if not check['ok']:
        raise SystemExit(check['message'])
    images_dir, labels_dir = split_dirs(data_path, data, args.split)
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if args.limit:
        images = images[:args.limit]
    thresholds = [float(t) for t in args.grid.split(',')]
    low = min(thresholds)

    rows = []
    for index, image in enumerate(images, 1):
        kwargs = {'source': str(image), 'conf': low, 'verbose': False}
        if args.imgsz:
            kwargs['imgsz'] = args.imgsz
        res = model.predict(**kwargs)[0]
        h, w = res.orig_shape
        polygons = list(res.masks.xy) if getattr(res, 'masks', None) is not None else []
        preds = []
        for i, box in enumerate(res.boxes):
            name = res.names[int(box.cls[0])]
            poly = polygons[i] if i < len(polygons) and len(polygons[i]) >= 3 else None
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            shape = poly.tolist() if poly is not None else cleanliness.box_polygon([x1, y1, x2, y2])
            preds.append({'group': cleanliness.class_info(name)['group'], 'conf': float(box.conf[0]),
                          'area_pct': 100 * cleanliness.polygon_area(shape) / (w * h)})
        rows.append({'image': image.name, 'gt': sorted(gt_groups(labels_dir / (image.stem + '.txt'), data_names)), 'pred': preds})
        if index % 25 == 0:
            print(f'{index}/{len(images)} ảnh')

    def present(row, group, t):
        return any(p['group'] == group and p['conf'] >= t and p['area_pct'] >= cleanliness.MIN_AREA_PCT for p in row['pred'])

    sweep = {}
    for group in REPORT_GROUPS + ['verdict_fail']:
        sweep[group] = {}
        for t in thresholds:
            tp = fp = fn = tn = 0
            for row in rows:
                if group == 'verdict_fail':
                    truth = any(g in BLOCKING for g in row['gt'])
                    guess = any(present(row, g, t) for g in BLOCKING)
                else:
                    truth, guess = group in row['gt'], present(row, group, t)
                tp += truth and guess; fp += (not truth) and guess
                fn += truth and not guess; tn += (not truth) and not guess
            sweep[group][str(t)] = metrics(tp, fp, fn, tn)

    chosen = {}
    for group, by_t in sweep.items():
        if not any(m['support'] for m in by_t.values()):
            chosen[group] = {'threshold': None, 'reason': 'không có ảnh chứa nhóm này trong tập đánh giá'}
            continue
        meeting = [float(t) for t, m in by_t.items() if m['recall'] is not None and m['recall'] >= args.target_recall]
        if meeting:
            t = max(meeting)
            chosen[group] = {'threshold': t, 'reason': f'ngưỡng cao nhất còn đạt recall ≥ {args.target_recall}'}
        else:
            t = max(by_t, key=lambda k: by_t[k]['f1'] or 0)
            chosen[group] = {'threshold': float(t), 'reason': f'không ngưỡng nào đạt recall {args.target_recall}; chọn F1 cao nhất'}
        chosen[group]['metrics'] = by_t[str(chosen[group]['threshold'])]

    map_result = None
    if not args.skip_map:
        if [n.lower() for n in data_names] == [n.lower() for n in model_names]:
            val = model.val(data=str(data_path), split={'valid': 'val'}.get(args.split, args.split), verbose=False, plots=False)
            map_result = {'box_map50_95': float(val.box.map), 'box_map50': float(val.box.map50)}
            if hasattr(val, 'seg'):
                map_result.update(mask_map50_95=float(val.seg.map), mask_map50=float(val.seg.map50))
        else:
            map_result = {'skipped': 'Tên lớp của dữ liệu khác mô hình; chỉ đánh giá mức ảnh theo nhóm vệ sinh.'}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {'created_at': datetime.now(timezone.utc).isoformat(), 'model': str(args.model), 'data': str(data_path),
              'split': args.split, 'images': len(rows), 'target_recall': args.target_recall,
              'min_area_pct': cleanliness.MIN_AREA_PCT, 'map': map_result, 'chosen_thresholds': chosen,
              'sweep': sweep, 'per_image': rows}
    (out / 'cleanliness_eval.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    labels = {k: cleanliness.GROUPS[k]['label_vi'] for k in REPORT_GROUPS}
    labels['verdict_fail'] = 'Kết luận CHƯA ĐẠT (gộp các nhóm chặn)'
    lines = [f'# Đánh giá mức ảnh theo bài toán vệ sinh hầm hàng', '',
             f'- Thời điểm: {report["created_at"]}', f'- Mô hình: `{args.model}`', f'- Dữ liệu: `{data_path}` (tập `{args.split}`, {len(rows)} ảnh)',
             f'- Mục tiêu recall khi chọn ngưỡng: {args.target_recall}; bỏ qua vùng < {cleanliness.MIN_AREA_PCT}% ảnh.', '']
    if map_result:
        lines += ['## mAP (Ultralytics)', '', '```', json.dumps(map_result, ensure_ascii=False, indent=2), '```', '']
    lines += ['## Ngưỡng đề xuất theo nhóm', '', '| Nhóm | Số ảnh có nhãn | Ngưỡng | Precision | Recall | F1 | Specificity | Ghi chú |',
              '|---|---:|---:|---:|---:|---:|---:|---|']
    for group, item in chosen.items():
        m = item.get('metrics') or {}
        lines.append(f'| {labels[group]} | {m.get("support", 0)} | {item["threshold"] if item["threshold"] is not None else "—"} | '
                     f'{fmt(m.get("precision"))} | {fmt(m.get("recall"))} | {fmt(m.get("f1"))} | {fmt(m.get("specificity"))} | {item["reason"]} |')
    lines += ['', '## Quét ngưỡng (recall / precision)', '', '| Nhóm | ' + ' | '.join(str(t) for t in thresholds) + ' |',
              '|---|' + '---:|' * len(thresholds)]
    for group, by_t in sweep.items():
        lines.append(f'| {labels[group]} | ' + ' | '.join(f'{fmt(by_t[str(t)]["recall"])} / {fmt(by_t[str(t)]["precision"])}' for t in thresholds) + ' |')
    lines += ['', 'Recall mức ảnh: trong các ảnh có nhóm lỗi theo nhãn, tỷ lệ ảnh hệ thống báo đúng nhóm đó. '
              'Specificity: trong các ảnh không có nhóm đó, tỷ lệ ảnh hệ thống không báo nhầm.']
    (out / 'cleanliness_eval.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Đã ghi {out / "cleanliness_eval.md"}')


if __name__ == '__main__':
    main()
