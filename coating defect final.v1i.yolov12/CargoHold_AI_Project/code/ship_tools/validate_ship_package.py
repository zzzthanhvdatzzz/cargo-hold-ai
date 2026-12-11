#!/usr/bin/env python3
"""Validate a 3D ship template package (model.glb + manifest.json) for Hold3D.

Usage:
  python3 validate_ship_package.py path/to/hold3d/assets/ships/<model_id>
"""
import json
import struct
import sys
from pathlib import Path

REQUIRED_FACES = ("floor", "fore", "aft", "port", "starboard")


def load_glb(path: Path):
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError("Tệp không phải định dạng glTF 2.0 binary (.glb)")
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        raise ValueError("Thiếu JSON chunk trong .glb")
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_offset = 20 + json_len
    bin_data = b""
    if bin_offset + 8 <= len(raw):
        bin_len, bin_type = struct.unpack_from("<II", raw, bin_offset)
        if bin_type == 0x004E4942:
            bin_data = raw[bin_offset + 8 : bin_offset + 8 + bin_len]
    return gltf, bin_data


def read_vec2_accessor(gltf, bin_data, acc_idx):
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 8)
    count = acc["count"]
    out = []
    for i in range(count):
        u, v = struct.unpack_from("<ff", bin_data, offset + i * stride)
        out.append((u, v))
    return out


def validate_package(pkg_dir: Path) -> list[str]:
    errors: list[str] = []
    manifest_path = pkg_dir / "manifest.json"
    if not manifest_path.is_file():
        return [f"Thiếu manifest.json trong {pkg_dir}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for key in ("id", "name", "vessel", "holds", "x_range"):
        if key not in manifest:
            errors.append(f"Thiếu trường '{key}' trong manifest.json")
    model_file = pkg_dir / manifest.get("model_file", "model.glb")
    if not model_file.is_file():
        errors.append(f"Thiếu tệp 3D: {model_file.name}")
        return errors

    gltf, bin_data = load_glb(model_file)
    nodes_by_name = {n.get("name"): n for n in gltf.get("nodes", []) if n.get("name")}
    meshes = gltf.get("meshes", [])

    # Check cutaway meshes
    for cname in manifest.get("vessel", {}).get("cutaway_meshes", []):
        if cname not in nodes_by_name:
            errors.append(f"Không thấy cutaway mesh '{cname}' trong {model_file.name}")

    # Check each hold & its inspectable surfaces + UV [0, 1]
    holds = manifest.get("holds", [])
    if not holds:
        errors.append("Danh sách holds trong manifest.json rỗng")
    for h in holds:
        hnode = h.get("node_name")
        if hnode not in nodes_by_name:
            errors.append(f"Thiếu node hầm '{hnode}' trong {model_file.name}")
        surfaces = {s["face"]: s for s in h.get("inspectable_surfaces", [])}
        for req_face in REQUIRED_FACES:
            if req_face not in surfaces:
                errors.append(f"{hnode}: thiếu bề mặt cơ bản '{req_face}' trong manifest.json")
        for face, spec in surfaces.items():
            mname = spec.get("mesh_name")
            node = nodes_by_name.get(mname)
            if not node or "mesh" not in node:
                errors.append(f"{hnode}: thiếu mesh '{mname}' trong {model_file.name}")
                continue
            mesh = meshes[node["mesh"]]
            uvs = []
            for prim in mesh.get("primitives", []):
                uv_acc = prim.get("attributes", {}).get("TEXCOORD_0")
                if uv_acc is not None:
                    uvs.extend(read_vec2_accessor(gltf, bin_data, uv_acc))
            if not uvs:
                errors.append(f"{mname}: thiếu UV (TEXCOORD_0)")
            else:
                us = [p[0] for p in uvs]
                vs = [p[1] for p in uvs]
                if min(us) < -1e-3 or max(us) > 1.001 or min(vs) < -1e-3 or max(vs) > 1.001:
                    errors.append(f"{mname}: UV vượt ngoài [0,1] (u=[{min(us):.3f},{max(us):.3f}], v=[{min(vs):.3f},{max(vs):.3f}])")

    # Check animations when hatch mechanism declared
    if manifest.get("vessel", {}).get("hatch_mechanism"):
        if not gltf.get("animations"):
            errors.append(f"{model_file.name}: khai báo hatch_mechanism nhưng chưa có animation glTF")

    return errors


def main():
    if len(sys.argv) < 2:
        print("Usage: validate_ship_package.py <package_dir> [<package_dir2> ...]")
        sys.exit(2)
    failed = False
    for arg in sys.argv[1:]:
        p = Path(arg).resolve()
        errs = validate_package(p)
        if errs:
            failed = True
            print(f"[FAIL] {p.name}:")
            for e in errs:
                print(f"  - {e}")
        else:
            m = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            print(f"[PASS] {p.name}: {m['name']} ({len(m['holds'])} holds, UV + cutaway + animations OK)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
