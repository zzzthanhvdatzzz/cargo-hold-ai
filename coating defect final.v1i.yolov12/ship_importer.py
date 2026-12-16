"""Import a Blender (.blend) or glTF (.glb) ship file into hold3d/assets/ships/."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import unicodedata
from pathlib import Path

from fastapi import HTTPException

MAX_SHIP_UPLOAD = 150 * 1024 * 1024
ALLOWED_EXTENSIONS = {'.blend', '.glb', '.json'}
GENERATOR_SCRIPT = Path(__file__).resolve().parent / 'CargoHold_AI_Project/code/ship_tools/generate_ship_template.py'
VALIDATOR_SCRIPT = Path(__file__).resolve().parent / 'CargoHold_AI_Project/code/ship_tools/validate_ship_package.py'


def _validate_generated_package(pkg_dir: Path) -> list[str]:
    if not VALIDATOR_SCRIPT.is_file():
        return []
    import importlib.util
    spec = importlib.util.spec_from_file_location('validate_ship_package', VALIDATOR_SCRIPT)
    if spec is None or spec.loader is None:
        return []
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_package(pkg_dir)
SURFACE_RE = re.compile(
    r'^(Hold_\d+)_(floor|fore|aft|port|starboard|hopper_port|hopper_starboard|topside_port|topside_starboard)(?:_\d+)?$'
)
SINGLE_HOLD_RE = re.compile(r'^(?:cargo[\s_-]*hold|hold)[\s_-]*0*(\d+)$', re.IGNORECASE)
CUTAWAY_RE = re.compile(r'^(?:Hull_Starboard_CargoZone_Cutaway|Deck_Main_Starboard|Deck_Railing_Starboard|Hold_\d+_(?:starboard|topside_starboard|hopper_starboard))$')
HATCH_RE = re.compile(r'^HatchCover_\d+$')

_BLENDER_EXPORT_SCRIPT = """import json, sys, bpy
argv = sys.argv[sys.argv.index('--') + 1:]
out_glb = argv[0]
bpy.ops.export_scene.gltf(
    filepath=out_glb,
    export_format='GLB',
    export_yup=True,
    export_apply=True,
    export_texcoords=True,
    export_normals=True,
    export_materials='EXPORT',
    export_animations=True,
)
"""


def find_blender() -> str | None:
    found = shutil.which('blender')
    if found:
        return found
    for candidate in (
        '/opt/homebrew/bin/blender',
        '/usr/local/bin/blender',
        '/Applications/Blender.app/Contents/MacOS/Blender',
    ):
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def slugify_id(raw_name: str, ships_dir: Path) -> str:
    ascii_name = unicodedata.normalize('NFKD', raw_name).encode('ascii', 'ignore').decode('ascii')
    base = re.sub(r'[^a-zA-Z0-9_-]+', '_', ascii_name).strip('_-').lower() or 'custom_ship'
    base = base[:70]
    candidate = base
    index = 2
    while (ships_dir / candidate).exists():
        candidate = f'{base}_{index}'
        index += 1
    return candidate


def _load_glb(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b'glTF':
        raise HTTPException(422, 'Tệp 3D không phải định dạng glTF 2.0 binary (.glb) hợp lệ')
    json_len, json_type = struct.unpack_from('<II', raw, 12)
    if json_type != 0x4E4F534A or 20 + json_len > len(raw):
        raise HTTPException(422, 'Tệp .glb bị thiếu hoặc hỏng phần JSON')
    try:
        return json.loads(raw[20:20 + json_len].decode('utf-8'))
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(422, 'Không đọc được metadata glTF trong tệp .glb')


def _mat_mul(a: list[float], b: list[float]) -> list[float]:
    # Column-major 4x4 matrices (glTF convention)
    out = [0.0] * 16
    for c in range(4):
        for r in range(4):
            out[c * 4 + r] = sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4))
    return out


def _node_local_matrix(node: dict) -> list[float]:
    if 'matrix' in node and len(node['matrix']) == 16:
        return [float(v) for v in node['matrix']]
    tx, ty, tz = node.get('translation', [0.0, 0.0, 0.0])
    qx, qy, qz, qw = node.get('rotation', [0.0, 0.0, 0.0, 1.0])
    sx, sy, sz = node.get('scale', [1.0, 1.0, 1.0])
    x2, y2, z2 = qx + qx, qy + qy, qz + qz
    xx, xy, xz = qx * x2, qx * y2, qx * z2
    yy, yz, zz = qy * y2, qy * z2, qz * z2
    wx, wy, wz = qw * x2, qw * y2, qw * z2
    return [
        (1.0 - (yy + zz)) * sx, (xy + wz) * sx, (xz - wy) * sx, 0.0,
        (xy - wz) * sy, (1.0 - (xx + zz)) * sy, (yz + wx) * sy, 0.0,
        (xz + wy) * sz, (yz - wx) * sz, (1.0 - (xx + yy)) * sz, 0.0,
        float(tx), float(ty), float(tz), 1.0,
    ]


def _transform_bbox(mat: list[float], bmin: list[float], bmax: list[float]) -> tuple[list[float], list[float]]:
    corners = [
        (x, y, z)
        for x in (bmin[0], bmax[0])
        for y in (bmin[1], bmax[1])
        for z in (bmin[2], bmax[2])
    ]
    xs, ys, zs = [], [], []
    for x, y, z in corners:
        xs.append(mat[0] * x + mat[4] * y + mat[8] * z + mat[12])
        ys.append(mat[1] * x + mat[5] * y + mat[9] * z + mat[13])
        zs.append(mat[2] * x + mat[6] * y + mat[10] * z + mat[14])
    return [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]


def _world_bboxes(gltf: dict) -> tuple[dict[str, tuple[list[float], list[float]]], list[str]]:
    nodes = gltf.get('nodes', [])
    meshes = gltf.get('meshes', [])
    accessors = gltf.get('accessors', [])
    children_set = {c for n in nodes for c in n.get('children', [])}
    roots = [i for i in range(len(nodes)) if i not in children_set]
    bboxes: dict[str, tuple[list[float], list[float]]] = {}
    all_names: list[str] = []
    identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    def walk(idx: int, parent_mat: list[float]) -> None:
        node = nodes[idx]
        world = _mat_mul(parent_mat, _node_local_matrix(node))
        name = node.get('name') or f'node_{idx}'
        all_names.append(name)
        if 'mesh' in node and 0 <= node['mesh'] < len(meshes):
            mesh = meshes[node['mesh']]
            mins, maxs = [], []
            for prim in mesh.get('primitives', []):
                pos_idx = prim.get('attributes', {}).get('POSITION')
                if pos_idx is None or pos_idx >= len(accessors):
                    continue
                acc = accessors[pos_idx]
                if 'min' in acc and 'max' in acc:
                    bmin, bmax = _transform_bbox(world, acc['min'], acc['max'])
                    mins.append(bmin)
                    maxs.append(bmax)
            if mins:
                bboxes[name] = (
                    [min(m[i] for m in mins) for i in range(3)],
                    [max(m[i] for m in maxs) for i in range(3)],
                )
        for child in node.get('children', []):
            walk(child, world)

    for r in roots:
        walk(r, identity)
    return bboxes, all_names


def build_manifest(gltf: dict, model_id: str, name: str, vessel_type: str) -> dict:
    bboxes, all_names = _world_bboxes(gltf)
    if not bboxes:
        raise HTTPException(422, 'Mô hình 3D không chứa lưới (mesh) hợp lệ nào')

    min_x = min(b[0][0] for b in bboxes.values())
    min_y = min(b[0][1] for b in bboxes.values())
    min_z = min(b[0][2] for b in bboxes.values())
    max_x = max(b[1][0] for b in bboxes.values())
    max_y = max(b[1][1] for b in bboxes.values())
    max_z = max(b[1][2] for b in bboxes.values())

    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)
    span_z = max(1.0, max_z - min_z)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    cz = (min_z + max_z) / 2.0
    diag = max(span_x, span_y, span_z)

    cameras = {
        'overview': {
            'pos': [round(cx + diag * 0.75, 2), round(cy + diag * 0.45, 2), round(cz + diag * 0.85, 2)],
            'target': [round(cx, 2), round(cy, 2), round(cz, 2)],
        },
        'bow': {
            'pos': [round(max_x + diag * 0.4, 2), round(cy + diag * 0.2, 2), round(cz + diag * 0.35, 2)],
            'target': [round(cx + span_x * 0.25, 2), round(cy, 2), round(cz, 2)],
        },
        'top': {
            'pos': [round(cx, 2), round(max_y + diag * 1.1, 2), round(cz + diag * 0.15, 2)],
            'target': [round(cx, 2), round(cy, 2), round(cz, 2)],
        },
        'port': {
            'pos': [round(cx + diag * 0.75, 2), round(cy + diag * 0.4, 2), round(cz - diag * 0.85, 2)],
            'target': [round(cx, 2), round(cy, 2), round(cz, 2)],
        },
    }

    cutaway_meshes = [n for n in all_names if CUTAWAY_RE.match(n)]
    hatch_meshes = sorted(n for n in all_names if HATCH_RE.match(n))

    holds_map: dict[str, list[tuple[str, str, tuple[list[float], list[float]]]]] = {}
    for mname, bbox in bboxes.items():
        m = SURFACE_RE.match(mname)
        if m:
            holds_map.setdefault(m.group(1), []).append((mname, m.group(2), bbox))

    holds = []
    def _hold_num(node_name: str) -> int:
        part = node_name.split('_')[1] if '_' in node_name else ''
        return int(part) if part.isdigit() else 9999

    for hnode in sorted(holds_map, key=lambda n: (_hold_num(n), n)):
        num = _hold_num(hnode) if _hold_num(hnode) != 9999 else len(holds) + 1
        items = holds_map[hnode]
        hmin = [min(b[0][i] for _, _, b in items) for i in range(3)]
        hmax = [max(b[1][i] for _, _, b in items) for i in range(3)]
        length_m = round(max(0.1, hmax[0] - hmin[0]), 2)
        width_m = round(max(0.1, hmax[2] - hmin[2]), 2)
        height_m = round(max(0.1, hmax[1] - hmin[1]), 2)
        surfaces = []
        seen_faces = set()
        for mname, face, (bmin, bmax) in items:
            if face in seen_faces:
                continue
            seen_faces.add(face)
            dx = round(max(0.1, bmax[0] - bmin[0]), 2)
            dy = round(max(0.1, bmax[1] - bmin[1]), 2)
            dz = round(max(0.1, bmax[2] - bmin[2]), 2)
            w_m, h_m = (dz, dx) if face == 'floor' else (dz, dy) if face in ('fore', 'aft') else (dx, dy)
            surfaces.append({
                'mesh_name': mname,
                'face': face,
                'width_m': w_m,
                'height_m': h_m,
                'gltf_bbox_min': [round(v, 3) for v in bmin],
                'gltf_bbox_max': [round(v, 3) for v in bmax],
            })
        holds.append({
            'hold_id': num,
            'node_name': hnode,
            'name': f'Hầm số {num}',
            'x_aft_m': round(hmin[0], 2),
            'x_fore_m': round(hmax[0], 2),
            'tank_top_length_m': length_m,
            'tank_top_width_m': width_m,
            'height_m': height_m,
            'volume_m3': round(length_m * width_m * height_m, 1),
            'inspectable_surfaces': surfaces,
        })

    if not holds:
        single_holds = []
        for mname, (bmin, bmax) in bboxes.items():
            sm = SINGLE_HOLD_RE.match(mname)
            if sm:
                single_holds.append((int(sm.group(1)), mname, bmin, bmax))
        for num, mname, hmin, hmax in sorted(single_holds):
            length_m = round(max(0.1, hmax[0] - hmin[0]), 2)
            width_m = round(max(0.1, hmax[2] - hmin[2]), 2)
            height_m = round(max(0.1, hmax[1] - hmin[1]), 2)
            holds.append({
                'hold_id': num,
                'node_name': mname,
                'name': f'Hầm số {num}',
                'x_aft_m': round(hmin[0], 2),
                'x_fore_m': round(hmax[0], 2),
                'tank_top_length_m': length_m,
                'tank_top_width_m': width_m,
                'height_m': height_m,
                'volume_m3': round(length_m * width_m * height_m, 1),
                'inspectable_surfaces': [],
            })

    return {
        'id': model_id,
        'name': name,
        'vessel_type': vessel_type or 'Mô hình tàu 3D tùy chỉnh',
        'model_file': 'model.glb',
        'x_range': [round(min_x - 2.0, 2), round(max_x + 2.0, 2)],
        'cutaway_zone': {
            'x_min': round(min_x + span_x * 0.15, 2),
            'x_max': round(max_x - span_x * 0.15, 2),
            'y_min': round(min_y, 2),
            'z_cut': round(cz + 0.2, 2),
        },
        'cameras': cameras,
        'vessel': {
            'name': name,
            'loa_m': round(span_x, 2),
            'beam_m': round(span_z, 2),
            'depth_m': round(span_y, 2),
            'cutaway_meshes': cutaway_meshes,
            'hatch_cover_meshes': hatch_meshes,
        },
        'holds': holds,
    }


def _num(val, lo: float, hi: float, field: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise HTTPException(422, f'Trường "{field}" phải là số hợp lệ')
    if not lo <= float(val) <= hi:
        raise HTTPException(422, f'Trường "{field}" phải nằm trong khoảng {lo}–{hi}')
    return float(val)


def normalize_ship_spec(raw_spec: dict, name_override: str, type_override: str, ships_dir: Path) -> dict:
    """Validate and auto-complete a ship JSON spec for generate_ship_template.py."""
    if not isinstance(raw_spec, dict):
        raise HTTPException(422, 'Tệp JSON thông số tàu phải là đối tượng JSON')

    display_name = (name_override or '').strip() or str(raw_spec.get('name') or '').strip() or 'Mẫu tàu 3D'
    display_name = display_name[:120]
    vessel_type = (type_override or '').strip() or str(raw_spec.get('vessel_type') or '').strip() or 'Tàu hàng rời'
    vessel_type = vessel_type[:120]

    raw_id = str(raw_spec.get('id') or '').strip()
    model_id = slugify_id(raw_id or display_name, ships_dir)

    loa = _num(raw_spec.get('loa_m', 150.0), 40.0, 450.0, 'loa_m')
    beam = _num(raw_spec.get('beam_m', 24.0), 8.0, 80.0, 'beam_m')
    depth = _num(raw_spec.get('depth_m', 13.0), 4.0, 40.0, 'depth_m')
    draft = _num(raw_spec.get('draft_m', round(depth * 0.68, 2)), 1.5, depth - 0.5, 'draft_m')
    dwt = int(raw_spec.get('dwt', 0)) if isinstance(raw_spec.get('dwt', 0), (int, float)) and not isinstance(raw_spec.get('dwt'), bool) else 0
    coaming_h = _num(raw_spec.get('coaming_height_m', round(max(0.9, min(1.8, depth * 0.085)), 2)), 0.4, 3.5, 'coaming_height_m')

    raw_holds = raw_spec.get('holds')
    if isinstance(raw_holds, list) and raw_holds:
        hold_count = len(raw_holds)
        if not 1 <= hold_count <= 15:
            raise HTTPException(422, 'Số hầm hàng phải từ 1 đến 15')
    else:
        hc = raw_spec.get('hold_count', 5)
        if isinstance(hc, bool) or not isinstance(hc, int) or not 1 <= hc <= 15:
            raise HTTPException(422, 'hold_count phải là số nguyên từ 1 đến 15')
        hold_count = hc
        raw_holds = [{} for _ in range(hold_count)]

    # Auto-layout holds evenly inside cargo zone [-0.68*half_l, +0.72*half_l] when coordinates are omitted.
    half_l = loa * 0.5
    zone_aft = -half_l * 0.68
    zone_fore = half_l * 0.72
    slot = (zone_fore - zone_aft) / hold_count
    gap = round(max(0.7, min(1.6, slot * 0.05)), 2)
    z_keel = -round(max(2.2, depth * 0.38), 2)
    hold_h_est = max(2.0, round((z_keel + depth) - 0.30, 2))

    holds = []
    for idx, h in enumerate(raw_holds, start=1):
        h = h if isinstance(h, dict) else {}
        hid = int(h.get('hold_id', idx)) if isinstance(h.get('hold_id'), int) and not isinstance(h.get('hold_id'), bool) else idx
        auto_fore = round(zone_fore - (idx - 1) * slot - gap * 0.5, 2)
        auto_aft = round(zone_fore - idx * slot + gap * 0.5, 2)
        if isinstance(h.get('x_aft_m'), (int, float)) and isinstance(h.get('x_fore_m'), (int, float)) and h['x_fore_m'] > h['x_aft_m'] + 1.0:
            x_aft = max(-half_l + 6.0, float(h['x_aft_m']))
            x_fore = min(half_l - 6.0, float(h['x_fore_m']))
            if x_fore <= x_aft + 1.0:
                x_aft, x_fore = auto_aft, auto_fore
        else:
            x_aft, x_fore = auto_aft, auto_fore

        span = round(x_fore - x_aft, 2)
        t_len = float(h.get('tank_top_length_m') or round(span * 0.90, 2))
        t_len = round(max(2.0, min(span, t_len)), 2)
        default_tw = round(beam * (0.70 if idx == 1 else (0.76 if idx == hold_count and hold_count > 2 else 0.84)), 2)
        t_wid = float(h.get('tank_top_width_m') or default_tw)
        t_wid = round(max(3.0, min(beam * 0.90, t_wid)), 2)
        h_len = float(h.get('hatch_length_m') or round(span * 0.74, 2))
        h_len = round(max(2.0, min(span - 0.4, h_len)), 2)
        h_wid = float(h.get('hatch_width_m') or round(min(t_wid * 0.82, beam * 0.56), 2))
        h_wid = round(max(2.5, min(beam * 0.68, h_wid)), 2)
        vol = float(h.get('volume_m3') or round(t_len * t_wid * hold_h_est * 0.88, 1))
        pos = str(h.get('position') or (f'Mũi (Hầm {hid})' if idx == 1 else (f'Đuôi (Hầm {hid})' if idx == hold_count and hold_count > 1 else f'Hầm {hid}')))[:80]
        hname = str(h.get('name') or (f'Hầm số {hid} (Mũi)' if idx == 1 else (f'Hầm số {hid} (Đuôi)' if idx == hold_count and hold_count > 1 else f'Hầm số {hid}')))[:120]
        holds.append({
            'hold_id': hid, 'name': hname, 'position': pos,
            'x_aft_m': x_aft, 'x_fore_m': x_fore,
            'tank_top_length_m': t_len, 'tank_top_width_m': t_wid,
            'hatch_length_m': h_len, 'hatch_width_m': h_wid,
            'volume_m3': round(max(1.0, vol), 1),
        })

    # Cranes: accept explicit list [{"x": ...}] or integer crane_count (placed on bulkheads between holds)
    cranes = []
    if isinstance(raw_spec.get('cranes'), list):
        for c in raw_spec['cranes'][:10]:
            if isinstance(c, dict) and isinstance(c.get('x'), (int, float)) and math.isfinite(c['x']):
                cranes.append({'x': round(max(-half_l + 8.0, min(half_l - 8.0, float(c['x']))), 2)})
    elif isinstance(raw_spec.get('crane_count'), int) and not isinstance(raw_spec.get('crane_count'), bool):
        n_cranes = max(0, min(10, raw_spec['crane_count']))
        sorted_h = sorted(holds, key=lambda item: item['x_aft_m'])
        mids = [round(0.5 * (sorted_h[i]['x_fore_m'] + sorted_h[i + 1]['x_aft_m']), 2) for i in range(len(sorted_h) - 1)]
        if n_cranes > len(mids) and sorted_h:
            mids.append(round(sorted_h[-1]['x_fore_m'] + 1.5, 2))
        cranes = [{'x': x} for x in mids[:n_cranes]]

    colors = {}
    if isinstance(raw_spec.get('colors'), dict):
        for k, rgb in raw_spec['colors'].items():
            if isinstance(rgb, list) and len(rgb) == 3 and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in rgb):
                colors[k] = [float(v) for v in rgb]

    return {
        'id': model_id,
        'name': display_name,
        'vessel_type': vessel_type,
        'dwt': dwt,
        'loa_m': loa,
        'beam_m': beam,
        'depth_m': depth,
        'draft_m': draft,
        'coaming_height_m': coaming_h,
        'colors': colors,
        'cranes': cranes,
        'holds': holds,
    }


def import_ship_spec(raw_spec: dict, name: str, vessel_type: str, ships_dir: Path) -> dict:
    """Build a full standards-compliant 3D ship package (with folding hatches & UV hold faces) from JSON spec."""
    blender_bin = find_blender()
    if not blender_bin:
        raise HTTPException(503, 'Máy chủ chưa cài Blender để tạo mô hình tàu 3D từ JSON')
    if not GENERATOR_SCRIPT.is_file():
        raise HTTPException(500, 'Thiếu script generate_ship_template.py trên máy chủ')

    ships_dir.mkdir(parents=True, exist_ok=True)
    spec = normalize_ship_spec(raw_spec, name, vessel_type, ships_dir)
    model_id = spec['id']

    with tempfile.TemporaryDirectory(prefix='cargohold_gen_') as tmp:
        tmp_dir = Path(tmp)
        spec_path = tmp_dir / 'spec.json'
        out_dir = tmp_dir / model_id
        spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding='utf-8')
        try:
            proc = subprocess.run(
                [blender_bin, '--background', '--factory-startup', '--python-exit-code', '1',
                 '--python', str(GENERATOR_SCRIPT), '--', '--spec', str(spec_path), '--out', str(out_dir)],
                capture_output=True, text=True, timeout=120,
            )
        except subprocess.TimeoutExpired:
            raise HTTPException(504, 'Tạo mô hình 3D quá thời gian (120 giây)')
        if proc.returncode != 0 or not (out_dir / 'model.glb').is_file() or not (out_dir / 'manifest.json').is_file():
            raise HTTPException(422, 'Không sinh được mô hình 3D từ thông số JSON; kiểm tra lại kích thước tàu và hầm')

        val_errors = _validate_generated_package(out_dir)
        if val_errors:
            raise HTTPException(422, 'Gói 3D vừa dựng chưa đạt chuẩn kỹ thuật: ' + '; '.join(val_errors[:3]))

        manifest = json.loads((out_dir / 'manifest.json').read_text(encoding='utf-8'))
        dest = ships_dir / model_id
        dest.mkdir(parents=True, exist_ok=False)
        try:
            shutil.copy2(out_dir / 'model.glb', dest / 'model.glb')
            shutil.copy2(out_dir / 'manifest.json', dest / 'manifest.json')
            shutil.copy2(spec_path, dest / 'spec.json')
        except Exception:
            shutil.rmtree(dest, ignore_errors=True)
            raise

    return {
        'id': model_id,
        'name': manifest['name'],
        'vessel_type': manifest['vessel_type'],
        'model_url': f'/hold3d/assets/ships/{model_id}/model.glb',
        'model_with_cargo_url': None,
        'manifest_url': f'/hold3d/assets/ships/{model_id}/manifest.json',
        'hold_count': len(manifest.get('holds', [])),
        'vessel': manifest.get('vessel', {}),
        'holds': manifest.get('holds', []),
        'x_range': manifest.get('x_range', [-90.0, 95.0]),
        'cutaway_zone': manifest.get('cutaway_zone'),
        'cameras': manifest.get('cameras', {}),
    }


def import_ship_model(raw: bytes, filename: str, name: str, vessel_type: str, ships_dir: Path) -> dict:
    clean_name = Path(filename or 'ship.blend').name
    suffix = Path(clean_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(422, 'Chỉ hỗ trợ tệp thông số JSON (.json), Blender (.blend) hoặc glTF (.glb)')
    if not raw:
        raise HTTPException(422, 'Tệp mô hình 3D rỗng')
    if suffix == '.json':
        try:
            parsed = json.loads(raw.decode('utf-8'))
        except (ValueError, UnicodeDecodeError):
            raise HTTPException(422, 'Tệp .json không đúng cú pháp JSON')
        return import_ship_spec(parsed, name, vessel_type, ships_dir)

    display_name = (name or '').strip() or Path(clean_name).stem.replace('_', ' ').strip() or 'Mẫu tàu 3D'
    display_name = display_name[:120]
    clean_type = (vessel_type or '').strip()[:120]

    ships_dir.mkdir(parents=True, exist_ok=True)
    model_id = slugify_id(display_name, ships_dir)

    with tempfile.TemporaryDirectory(prefix='cargohold_ship_') as tmp:
        tmp_dir = Path(tmp)
        glb_path = tmp_dir / 'model.glb'
        if suffix == '.blend':
            blender_bin = find_blender()
            if not blender_bin:
                raise HTTPException(503, 'Máy chủ chưa cài Blender để chuyển đổi tệp .blend (hỗ trợ sẵn tệp .glb)')
            blend_path = tmp_dir / 'input.blend'
            blend_path.write_bytes(raw)
            script_path = tmp_dir / 'export_glb.py'
            script_path.write_text(_BLENDER_EXPORT_SCRIPT, encoding='utf-8')
            try:
                proc = subprocess.run(
                    [blender_bin, '--background', '--factory-startup', str(blend_path),
                     '--python-exit-code', '1', '--python', str(script_path), '--', str(glb_path)],
                    capture_output=True, text=True, timeout=120,
                )
            except subprocess.TimeoutExpired:
                raise HTTPException(504, 'Chuyển đổi tệp .blend quá thời gian (120 giây)')
            if proc.returncode != 0 or not glb_path.is_file():
                raise HTTPException(422, 'Không chuyển đổi được tệp .blend sang .glb; kiểm tra lại tệp Blender')
        else:
            glb_path.write_bytes(raw)

        gltf = _load_glb(glb_path)
        manifest = build_manifest(gltf, model_id, display_name, clean_type)

        dest = ships_dir / model_id
        dest.mkdir(parents=True, exist_ok=False)
        try:
            shutil.copy2(glb_path, dest / 'model.glb')
            (dest / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception:
            shutil.rmtree(dest, ignore_errors=True)
            raise

    return {
        'id': model_id,
        'name': manifest['name'],
        'vessel_type': manifest['vessel_type'],
        'model_url': f'/hold3d/assets/ships/{model_id}/model.glb',
        'model_with_cargo_url': None,
        'manifest_url': f'/hold3d/assets/ships/{model_id}/manifest.json',
        'hold_count': len(manifest['holds']),
        'vessel': manifest['vessel'],
        'holds': manifest['holds'],
        'x_range': manifest['x_range'],
        'cutaway_zone': manifest['cutaway_zone'],
        'cameras': manifest['cameras'],
    }
