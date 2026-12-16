#!/usr/bin/env python3
"""Parametric Bulk Carrier / General Cargo 3D Ship Template Generator for Blender.

Generates a standards-compliant Ship Template Package (model.glb + manifest.json + optional .blend)
with any number of cargo holds (e.g., 3, 4, 5, 7, 9), UV-mapped inspectable hold surfaces [0,1]x[0,1],
articulated 4-panel hydraulic folding hatch covers + baked glTF animations, and Starboard Cutaway meshes.

Usage:
  blender --background --python generate_ship_template.py -- \
      --spec specs/panamax_75000_7holds.json \
      --out ../hold3d/assets/ships/panamax_75000
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True, help="Path to ship JSON spec")
    p.add_argument("--out", required=True, help="Output package directory")
    p.add_argument("--save-blend", action="store_true", help="Also save .blend next to model.glb")
    return p.parse_args(argv)


def make_pbr_mat(name, color, roughness=0.5, metallic=0.3, alpha=1.0, emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name=name)
    if hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
    if emission is not None and emission_strength > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (emission[0], emission[1], emission[2], 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    mat.diffuse_color = (color[0], color[1], color[2], alpha)
    return mat


def add_box(bm, center, size, mat_idx=0, rot_euler=(0, 0, 0), bevel_w=0.0):
    mat = (
        Matrix.Translation(center)
        @ Matrix.Rotation(rot_euler[2], 4, "Z")
        @ Matrix.Rotation(rot_euler[1], 4, "Y")
        @ Matrix.Rotation(rot_euler[0], 4, "X")
        @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    )
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    faces = list({f for v in ret["verts"] for f in v.link_faces})
    for f in faces:
        f.material_index = mat_idx
    if bevel_w > 0.0:
        edges = list({e for f in faces for e in f.edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel_w, segments=1, affect="EDGES", clamp_overlap=True)


def add_cyl(bm, p1, p2, r1, r2, segs=12, mat_idx=0):
    v1, v2 = Vector(p1), Vector(p2)
    axis = v2 - v1
    if axis.length < 1e-5:
        return
    z_dir = axis.normalized()
    up = Vector((0, 0, 1)) if abs(z_dir.z) < 0.9 else Vector((1, 0, 0))
    x_dir = up.cross(z_dir).normalized()
    y_dir = z_dir.cross(x_dir).normalized()
    xform = Matrix.Translation((v1 + v2) * 0.5) @ Matrix((x_dir, y_dir, z_dir)).transposed().to_4x4()
    ret = bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=axis.length, matrix=xform
    )
    for v in ret["verts"]:
        for f in v.link_faces:
            f.material_index = mat_idx
            f.smooth = True


def add_beam(bm, p1, p2, w_side, h_up, mat_idx=0, bevel_w=0.0):
    v1, v2 = Vector(p1), Vector(p2)
    axis = v2 - v1
    if axis.length < 1e-5:
        return
    x_dir = axis.normalized()
    up_ref = Vector((0, 0, 1)) if abs(x_dir.z) < 0.95 else Vector((0, 1, 0))
    y_dir = up_ref.cross(x_dir).normalized()
    z_dir = x_dir.cross(y_dir).normalized()
    xform = (
        Matrix.Translation((v1 + v2) * 0.5)
        @ Matrix((x_dir, y_dir, z_dir)).transposed().to_4x4()
        @ Matrix.Diagonal((axis.length, w_side, h_up, 1.0))
    )
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=xform)
    faces = list({f for v in ret["verts"] for f in v.link_faces})
    for f in faces:
        f.material_index = mat_idx
    if bevel_w > 0.0:
        bmesh.ops.bevel(bm, geom=list({e for f in faces for e in f.edges}), offset=bevel_w, segments=1, affect="EDGES", clamp_overlap=True)


def create_uv_surface_obj(name, parent, coll, mat_names, grid_pts, grid_uvs, flip_normal=False, mat_fn=None, custom_props=None):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    nrows, ncols = len(grid_pts), len(grid_pts[0])
    vgrid = [[bm.verts.new(grid_pts[r][c]) for c in range(ncols)] for r in range(nrows)]
    for r in range(nrows - 1):
        for c in range(ncols - 1):
            verts = [vgrid[r][c], vgrid[r][c + 1], vgrid[r + 1][c + 1], vgrid[r + 1][c]]
            uvs = [grid_uvs[r][c], grid_uvs[r][c + 1], grid_uvs[r + 1][c + 1], grid_uvs[r + 1][c]]
            if flip_normal:
                verts.reverse()
                uvs.reverse()
            try:
                f = bm.faces.new(verts)
                f.material_index = mat_fn(r, c) if mat_fn else 0
                for loop, uv in zip(f.loops, uvs):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_names:
        mesh.materials.append(bpy.data.materials[m])
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    obj.parent = parent
    if custom_props:
        for k, v in custom_props.items():
            obj[k] = v
    return obj


def build_ship(spec: dict, out_dir: Path, save_blend: bool = False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    loa = float(spec["loa_m"])
    beam = float(spec["beam_m"])
    depth = float(spec["depth_m"])
    draft = float(spec["draft_m"])
    half_l = loa * 0.5
    half_b = beam * 0.5

    # Vertical reference: Tank top = 0.15m, double bottom thickness = 0.36 * depth (scaled realistically)
    z_keel = -round(max(2.2, depth * 0.38), 2)
    z_deck = round(z_keel + depth, 2)
    z_wl = round(z_keel + draft, 2)
    z_boot_lo = round(z_wl + 0.25, 2)
    z_boot_hi = round(z_wl + 0.65, 2)
    z_floor = 0.15
    hold_h = round(z_deck - 0.15 - z_floor, 2)
    z_stool = round(z_floor + hold_h * 0.27, 2)
    z_hopper = round(z_floor + hold_h * 0.44, 2)
    z_side_top = round(z_floor + hold_h * 0.72, 2)
    z_deck_in = round(z_deck - 0.15, 2)
    coaming_h = float(spec.get("coaming_height_m", 1.5))
    z_hinge = round(z_deck + coaming_h + 0.05, 2)

    palette = spec.get("colors", {})
    mats_def = {
        "Mat_Hull_AntiFouling": (palette.get("antifouling", [0.54, 0.14, 0.10]), 0.55, 0.30, 1.0, None, 0.0),
        "Mat_Hull_BootTop":     (palette.get("boottop", [0.88, 0.90, 0.92]), 0.48, 0.15, 1.0, None, 0.0),
        "Mat_Hull_Black":       (palette.get("hull_upper", [0.10, 0.14, 0.20]), 0.52, 0.35, 1.0, None, 0.0),
        "Mat_Deck_OxideRed":    (palette.get("deck", [0.48, 0.19, 0.15]), 0.58, 0.28, 1.0, None, 0.0),
        "Mat_Coaming_Red":      (palette.get("coaming", [0.64, 0.20, 0.15]), 0.50, 0.32, 1.0, None, 0.0),
        "Mat_Hatch_Cover":      (palette.get("hatch", [0.68, 0.22, 0.16]), 0.46, 0.35, 1.0, None, 0.0),
        "Mat_Hatch_Rib":        (palette.get("hatch_rib", [0.76, 0.27, 0.20]), 0.44, 0.38, 1.0, None, 0.0),
        "Mat_Hold_Epoxy":       ([0.66, 0.70, 0.74], 0.54, 0.25, 1.0, None, 0.0),
        "Mat_Hold_Corrugation": ([0.60, 0.65, 0.70], 0.52, 0.28, 1.0, None, 0.0),
        "Mat_Hold_Stool":       ([0.52, 0.57, 0.63], 0.56, 0.30, 1.0, None, 0.0),
        "Mat_Hold_Hopper":      ([0.46, 0.51, 0.57], 0.55, 0.32, 1.0, None, 0.0),
        "Mat_TankTop":          ([0.34, 0.39, 0.45], 0.60, 0.42, 1.0, None, 0.0),
        "Mat_DoubleBottom":     ([0.22, 0.26, 0.31], 0.62, 0.45, 1.0, None, 0.0),
        "Mat_SideFrame":        ([0.58, 0.63, 0.68], 0.52, 0.38, 1.0, None, 0.0),
        "Mat_BilgeWell":        ([0.16, 0.20, 0.25], 0.60, 0.50, 1.0, None, 0.0),
        "Mat_PureWhite":        ([0.95, 0.96, 0.98], 0.40, 0.20, 1.0, None, 0.0),
        "Mat_DarkSteel":        ([0.20, 0.24, 0.28], 0.42, 0.68, 1.0, None, 0.0),
        "Mat_Propeller_Bronze": ([0.84, 0.66, 0.23], 0.30, 0.85, 1.0, None, 0.0),
        "Mat_CompassDeck_Green":([0.20, 0.45, 0.32], 0.52, 0.15, 1.0, None, 0.0),
        "Mat_Funnel_Accent":    (palette.get("funnel", [0.12, 0.32, 0.58]), 0.42, 0.25, 1.0, None, 0.0),
        "Mat_Lifeboat_Orange":  ([0.95, 0.36, 0.08], 0.38, 0.15, 1.0, None, 0.0),
        "Mat_Bridge_Glass":     ([0.08, 0.28, 0.44], 0.08, 0.85, 0.82, None, 0.0),
        "Mat_Safety_Yellow":    ([0.90, 0.70, 0.15], 0.42, 0.35, 1.0, None, 0.0),
        "Mat_Hook_Red":         ([0.84, 0.21, 0.16], 0.42, 0.45, 1.0, None, 0.0),
    }
    for mname, (c, r, m, a, em, es) in mats_def.items():
        make_pbr_mat(mname, c, r, m, a, em, es)

    colls = {}
    for cname in ("01_Hull_And_Decks", "02_Cargo_Holds", "03_Hatch_Covers", "04_Cranes_And_Superstructure"):
        c = bpy.data.collections.new(cname)
        scene.collection.children.link(c)
        colls[cname] = c

    ship_root = bpy.data.objects.new(f"Ship_{spec['id']}", None)
    ship_root["vessel_type"] = spec["vessel_type"]
    ship_root["dwt"] = spec.get("dwt", 0)
    ship_root["loa_m"] = loa
    ship_root["beam_m"] = beam
    ship_root["depth_m"] = depth
    ship_root["draft_m"] = draft
    colls["01_Hull_And_Decks"].objects.link(ship_root)

    # Cargo zone bounds from holds list (fore-to-aft)
    holds_in = spec["holds"]
    x_cargo_fore = max(h["x_fore_m"] for h in holds_in) + 0.35
    x_cargo_aft = min(h["x_aft_m"] for h in holds_in) - 0.35
    x_par_aft = -half_l * 0.62
    x_par_fore = half_l * 0.55

    def eval_half_beam(x, z):
        h_norm = max(0.0, min(1.25, (z - z_keel) / depth))
        bilge = math.sqrt(max(0.001, 2.0 * (h_norm / 0.16) - (h_norm / 0.16) ** 2)) if h_norm < 0.16 else 1.0
        if x_par_aft <= x <= x_par_fore:
            flare = 1.0 + 0.015 * (h_norm - 0.78) / 0.22 if h_norm > 0.78 else 1.0
            return half_b * bilge * min(1.008, flare)
        elif x > x_par_fore:
            s = max(0.0, (x - x_par_fore) / max(1.0, half_l - 1.5 - x_par_fore))
            p = 2.65 + (1.85 - 2.65) * min(1.15, h_norm)
            w = half_b * max(0.0, 1.0 - (s ** p)) * bilge
            if x > half_l * 0.83 and (z_keel + 0.2) < z < (z_wl - 0.8):
                bx = (x - half_l * 0.94) / (half_l * 0.075)
                bz = (z - (z_keel + depth * 0.28)) / (depth * 0.22)
                if bx * bx + bz * bz < 1.0:
                    w = max(w, half_b * 0.22 * math.sqrt(1.0 - bx * bx - bz * bz))
            return w
        else:
            s = max(0.0, (x_par_aft - x) / max(1.0, half_l + x_par_aft))
            upper_f = max(0.0, 1.0 - 0.45 * (s ** 1.7))
            lower_f = max(0.0, 1.0 - (min(1.0, s * 1.06) ** 1.45))
            blend = min(1.0, h_norm) ** 1.15
            w = half_b * (lower_f * (1.0 - blend) + upper_f * blend) * bilge
            if z < 0.0 and s < 0.88:
                w = max(w, 0.75 * (1.0 - s * 0.55))
            return w

    def max_hull_z(x):
        if x > x_cargo_fore:
            span = max(1.0, half_l - x_cargo_fore)
            return z_deck + 2.4 * (((x - x_cargo_fore) / span) ** 1.15)
        if x < x_cargo_aft:
            span = max(1.0, half_l + x_cargo_aft)
            return z_deck + 0.9 * (((x_cargo_aft - x) / span) ** 1.3)
        return z_deck

    def hull_mat_idx(zm):
        return 0 if zm < z_boot_lo else (1 if zm <= z_boot_hi else 2)

    # 1. HULL (Port, Starboard ends+keel+transom, Starboard cutaway cargo zone)
    x_steps = sorted(
        set(
            [round(-half_l + (half_l * 2.0) * i / 70.0, 2) for i in range(71)]
            + [round(x_cargo_aft, 2), round(x_cargo_fore, 2), round(half_l + 0.5, 2)]
        )
    )
    z_steps = sorted(
        set(
            [
                z_keel,
                round(z_keel + depth * 0.08, 2),
                round(z_keel + depth * 0.22, 2),
                round(z_keel + depth * 0.38, 2),
                0.0,
                round(z_wl * 0.5, 2),
                z_boot_lo,
                z_boot_hi,
                round((z_boot_hi + z_deck) * 0.5, 2),
                z_deck,
                round(z_deck + 1.3, 2),
                round(z_deck + 2.45, 2),
            ]
        )
    )

    def build_hull_part(name, mode):
        bm = bmesh.new()
        nx, nz = len(x_steps), len(z_steps)

        def add_side(y_sign, ffilter=None):
            grid = []
            for x in x_steps:
                tz = max_hull_z(x)
                row = []
                for zr in z_steps:
                    z = min(zr, tz)
                    row.append((bm.verts.new((x, y_sign * eval_half_beam(x, z), z)), z))
                grid.append(row)
            for ix in range(nx - 1):
                xm = 0.5 * (x_steps[ix] + x_steps[ix + 1])
                for iz in range(nz - 1):
                    v00, z00 = grid[ix][iz]
                    v10, z10 = grid[ix + 1][iz]
                    v11, z11 = grid[ix + 1][iz + 1]
                    v01, z01 = grid[ix][iz + 1]
                    if abs(z01 - z00) < 1e-4 and abs(z11 - z10) < 1e-4:
                        continue
                    zm = 0.25 * (z00 + z10 + z11 + z01)
                    if ffilter and not ffilter(xm, zm):
                        continue
                    verts = (v00, v01, v11, v10) if y_sign > 0 else (v00, v10, v11, v01)
                    try:
                        f = bm.faces.new(verts)
                        f.material_index = hull_mat_idx(zm)
                        f.smooth = True
                    except ValueError:
                        pass

        if mode == "port":
            add_side(+1)
        elif mode == "stbd_cargo":
            add_side(-1, lambda xm, zm: x_cargo_aft <= xm <= x_cargo_fore and zm >= 0.0)
        else:
            add_side(-1, lambda xm, zm: not (x_cargo_aft <= xm <= x_cargo_fore and zm >= 0.0))
            for ix in range(nx - 1):
                x1, x2 = x_steps[ix], x_steps[ix + 1]
                w1, w2 = eval_half_beam(x1, z_keel + 0.05), eval_half_beam(x2, z_keel + 0.05)
                if w1 < 0.02 and w2 < 0.02:
                    continue
                vs = [bm.verts.new(p) for p in [(x1, -w1, z_keel), (x1, w1, z_keel), (x2, w2, z_keel), (x2, -w2, z_keel)]]
                try:
                    bm.faces.new(vs).material_index = 0
                except ValueError:
                    pass
            for iz in range(nz - 1):
                z1, z2 = min(z_steps[iz], z_deck + 0.9), min(z_steps[iz + 1], z_deck + 0.9)
                if z2 - z1 < 1e-4:
                    continue
                w1, w2 = eval_half_beam(-half_l, z1), eval_half_beam(-half_l, z2)
                if w1 > 0.05 or w2 > 0.05:
                    vs = [bm.verts.new(p) for p in [(-half_l, w1, z1), (-half_l, -w1, z1), (-half_l, -w2, z2), (-half_l, w2, z2)]]
                    try:
                        bm.faces.new(vs).material_index = hull_mat_idx(0.5 * (z1 + z2))
                    except ValueError:
                        pass

        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.01)
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        for mn in ("Mat_Hull_AntiFouling", "Mat_Hull_BootTop", "Mat_Hull_Black"):
            mesh.materials.append(bpy.data.materials[mn])
        obj = bpy.data.objects.new(name, mesh)
        colls["01_Hull_And_Decks"].objects.link(obj)
        obj.parent = ship_root

    build_hull_part("Hull_Port", "port")
    build_hull_part("Hull_Starboard_Ends_And_Keel", "stbd_ends")
    build_hull_part("Hull_Starboard_CargoZone_Cutaway", "stbd_cargo")

    # Rudder, propeller, bulbous nose, anchors, double bottom & decks
    bm_prop = bmesh.new()
    add_box(bm_prop, (-half_l + 2.8, 0.0, z_keel * 0.48), (3.6, 0.6, abs(z_keel) * 0.85), mat_idx=0, bevel_w=0.08)
    add_cyl(bm_prop, (-half_l + 9.5, 0.0, z_keel * 0.55), (-half_l + 5.6, 0.0, z_keel * 0.55), 0.72, 0.52, segs=16, mat_idx=1)
    for k in range(4):
        ang = (k / 4.0) * math.tau + 0.4
        add_box(
            bm_prop,
            (-half_l + 6.4, math.sin(ang) * 1.65, z_keel * 0.55 + math.cos(ang) * 1.65),
            (0.28, 0.95, 2.7),
            mat_idx=1,
            rot_euler=(ang, 0.32, 0.0),
            bevel_w=0.05,
        )
    add_cyl(bm_prop, (half_l * 0.86, 0.0, z_keel * 0.42), (half_l + 0.4, 0.0, z_keel * 0.34), half_b * 0.21, half_b * 0.05, segs=20, mat_idx=0)
    bmesh.ops.recalc_face_normals(bm_prop, faces=bm_prop.faces)
    m_prop = bpy.data.meshes.new("Propulsion_And_Bulb")
    bm_prop.to_mesh(m_prop)
    bm_prop.free()
    for mn in ("Mat_Hull_AntiFouling", "Mat_Propeller_Bronze", "Mat_DarkSteel"):
        m_prop.materials.append(bpy.data.materials[mn])
    o_prop = bpy.data.objects.new("Propulsion_And_Bulb", m_prop)
    colls["01_Hull_And_Decks"].objects.link(o_prop)
    o_prop.parent = ship_root

    # Double bottom
    bm_db = bmesh.new()
    db_xs = [x_cargo_aft + (x_cargo_fore - x_cargo_aft) * i / 12.0 for i in range(13)]
    for i in range(len(db_xs) - 1):
        x1, x2 = db_xs[i], db_xs[i + 1]
        w1b, w2b = max(1.0, eval_half_beam(x1, z_keel + 0.3) - 0.35), max(1.0, eval_half_beam(x2, z_keel + 0.3) - 0.35)
        w1t, w2t = max(1.0, eval_half_beam(x1, 0.0) - 0.45), max(1.0, eval_half_beam(x2, 0.0) - 0.45)
        vs = [bm_db.verts.new(p) for p in [
            (x1, -w1b, z_keel + 0.08), (x2, -w2b, z_keel + 0.08), (x2, w2b, z_keel + 0.08), (x1, w1b, z_keel + 0.08),
            (x1, -w1t, 0.0), (x2, -w2t, 0.0), (x2, w2t, 0.0), (x1, w1t, 0.0),
        ]]
        for q in [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (2, 6, 7, 3), (0, 3, 7, 4), (1, 5, 6, 2)]:
            try:
                bm_db.faces.new([vs[k] for k in q]).material_index = 0
            except ValueError:
                pass
    bmesh.ops.recalc_face_normals(bm_db, faces=bm_db.faces)
    m_db = bpy.data.meshes.new("DoubleBottom")
    bm_db.to_mesh(m_db)
    bm_db.free()
    m_db.materials.append(bpy.data.materials["Mat_DoubleBottom"])
    o_db = bpy.data.objects.new("DoubleBottom", m_db)
    colls["01_Hull_And_Decks"].objects.link(o_db)
    o_db.parent = ship_root

    # Weather decks (Port + Forecastle + Poop, separate Starboard main deck, Cross-deck strips)
    def build_deck_obj(name, mode):
        bm = bmesh.new()
        def add_strip(xa, xb, steps, z_fn, inner_y=0.0, s_mode="both"):
            for i in range(steps):
                x1 = xa + (xb - xa) * i / steps
                x2 = xa + (xb - xa) * (i + 1) / steps
                z1, z2 = z_fn(x1), z_fn(x2)
                w1, w2 = max(0.15, eval_half_beam(x1, z1) - 0.08), max(0.15, eval_half_beam(x2, z2) - 0.08)
                spans = [(-w1, w1, -w2, w2)] if s_mode == "both" else ([(inner_y, w1, inner_y, w2)] if s_mode == "port" else [(-w1, -inner_y, -w2, -inner_y)])
                for ya1, yb1, ya2, yb2 in spans:
                    if yb1 - ya1 < 0.05 and yb2 - ya2 < 0.05:
                        continue
                    vs = [bm.verts.new(p) for p in [
                        (x1, ya1, z1), (x2, ya2, z2), (x2, yb2, z2), (x1, yb1, z1),
                        (x1, ya1, z1 - 0.4), (x2, ya2, z2 - 0.4), (x2, yb2, z2 - 0.4), (x1, yb1, z1 - 0.4),
                    ]]
                    for q in [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (2, 6, 7, 3), (0, 3, 7, 4), (1, 5, 6, 2)]:
                        try:
                            bm.faces.new([vs[k] for k in q]).material_index = 0
                        except ValueError:
                            pass
        max_hhw = max(h["hatch_width_m"] * 0.5 for h in holds_in)
        if mode == "main_port":
            add_strip(x_cargo_fore, half_l - 0.6, 24, max_hull_z, 0.0, "both")
            add_strip(-half_l, x_cargo_aft, 18, max_hull_z, 0.0, "both")
            add_strip(x_cargo_aft, x_cargo_fore, 40, lambda x: z_deck, max_hhw, "port")
        elif mode == "main_stbd":
            add_strip(x_cargo_aft, x_cargo_fore, 40, lambda x: z_deck, max_hhw, "stbd")
        elif mode == "cross":
            # Fill gaps between hatches + ends
            sorted_h = sorted(holds_in, key=lambda item: item["x_aft_m"])
            prev_x = x_cargo_aft
            for h in sorted_h:
                xc = 0.5 * (h["x_aft_m"] + h["x_fore_m"])
                hx0 = xc - h["hatch_length_m"] * 0.5
                hx1 = xc + h["hatch_length_m"] * 0.5
                if hx0 > prev_x + 0.1:
                    add_box(bm, (0.5 * (prev_x + hx0), 0.0, z_deck - 0.2), (hx0 - prev_x + 0.1, max_hhw * 2.0 + 0.4, 0.42), 0, bevel_w=0.04)
                prev_x = hx1
            if x_cargo_fore > prev_x + 0.1:
                add_box(bm, (0.5 * (prev_x + x_cargo_fore), 0.0, z_deck - 0.2), (x_cargo_fore - prev_x + 0.1, max_hhw * 2.0 + 0.4, 0.42), 0, bevel_w=0.04)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(bpy.data.materials["Mat_Deck_OxideRed"])
        obj = bpy.data.objects.new(name, mesh)
        colls["01_Hull_And_Decks"].objects.link(obj)
        obj.parent = ship_root

    build_deck_obj("Decks_Forecastle_Poop_Port", "main_port")
    build_deck_obj("Deck_Main_Starboard", "main_stbd")
    build_deck_obj("Deck_CrossStrips", "cross")

    # 2. CARGO HOLDS (UV [0,1]x[0,1] per inspectable surface) + ARTICULATED 4-PANEL HATCH COVERS
    hopper_inset = round(min(3.6, half_b * 0.28), 2)

    def w_side_at(x, z=z_hopper):
        return min(half_b - 0.38, max(2.2, eval_half_beam(x, z) - 0.35))

    def w_floor_at(x, nom_hw):
        return min(nom_hw, max(1.8, eval_half_beam(x, z_floor) - hopper_inset))

    cutaway_meshes = ["Hull_Starboard_CargoZone_Cutaway", "Deck_Main_Starboard"]
    manifest_holds = []
    moving_objs = []
    MAX_RAD = math.radians(85.0)
    scene.frame_start = 1
    scene.frame_end = 120

    for h in holds_in:
        hid = int(h["hold_id"])
        tag = f"Hold_{hid:02d}"
        x_aft, x_fore = float(h["x_aft_m"]), float(h["x_fore_m"])
        xc = 0.5 * (x_aft + x_fore)
        hlen, hwid = float(h["hatch_length_m"]), float(h["hatch_width_m"])
        nom_floor_hw = min(half_b - hopper_inset, float(h["tank_top_width_m"]) * 0.5)
        hhw = hwid * 0.5

        h_empty = bpy.data.objects.new(tag, None)
        h_empty["hold_id"] = hid
        h_empty["hold_name"] = h["name"]
        colls["02_Cargo_Holds"].objects.link(h_empty)
        h_empty.parent = ship_root

        nx, ny_f = 10, 8
        # Floor
        pts, uvs = [], []
        for ix in range(nx + 1):
            v = ix / nx
            x = x_aft + (x_fore - x_aft) * v
            wf = w_floor_at(x, nom_floor_hw)
            pts.append([(x, wf * (1.0 - 2.0 * (iy / ny_f)), z_floor) for iy in range(ny_f + 1)])
            uvs.append([(iy / ny_f, v) for iy in range(ny_f + 1)])
        create_uv_surface_obj(
            f"{tag}_floor", h_empty, colls["02_Cargo_Holds"], ["Mat_TankTop"], pts, uvs, flip_normal=True,
            custom_props={"hold_id": hid, "face": "floor", "width_m": h["tank_top_width_m"], "height_m": h["tank_top_length_m"]},
        )

        # Port & Starboard strips (hopper, vertical side, topside)
        def build_strip(fkey, y_sign, zb, zt, yb_fn, yt_fn, mname):
            pts_s, uvs_s = [], []
            for iz in range(5):
                v = iz / 4.0
                z = zb + (zt - zb) * v
                prow, urow = [], []
                for ix in range(nx + 1):
                    u = ix / nx
                    x = (x_aft + (x_fore - x_aft) * u) if y_sign > 0 else (x_fore - (x_fore - x_aft) * u)
                    y = y_sign * (yb_fn(x) * (1.0 - v) + yt_fn(x) * v)
                    prow.append((x, y, z))
                    urow.append((u, v))
                pts_s.append(prow)
                uvs_s.append(urow)
            create_uv_surface_obj(
                f"{tag}_{fkey}", h_empty, colls["02_Cargo_Holds"], [mname], pts_s, uvs_s, flip_normal=False,
                custom_props={"hold_id": hid, "face": fkey, "width_m": round(x_fore - x_aft, 2), "height_m": round(zt - zb, 2)},
            )

        for y_sign, sname in ((+1, "port"), (-1, "starboard")):
            build_strip(f"hopper_{sname}", y_sign, z_floor, z_hopper, lambda x: w_floor_at(x, nom_floor_hw), lambda x: w_side_at(x, z_hopper), "Mat_Hold_Hopper")
            build_strip(sname, y_sign, z_hopper, z_side_top, lambda x: w_side_at(x, z_hopper), lambda x: w_side_at(x, z_side_top), "Mat_Hold_Epoxy")
            build_strip(f"topside_{sname}", y_sign, z_side_top, z_deck_in, lambda x: w_side_at(x, z_side_top), lambda x: min(hhw, w_side_at(x, z_deck_in) - 0.4), "Mat_Hold_Hopper")
        cutaway_meshes.extend([f"{tag}_starboard", f"{tag}_topside_starboard", f"{tag}_hopper_starboard"])

        # Fore & Aft corrugated bulkheads + lower stool
        def build_bh(fkey, xw, in_sign):
            w_max = w_side_at(xw, z_hopper)
            z_lvls = [z_floor, z_stool, z_hopper, z_side_top, z_deck_in]
            ncols = 40
            pts_b, uvs_b = [], []
            for z in z_lvls:
                v = (z - z_floor) / (z_deck_in - z_floor)
                if z <= z_floor + 0.01:
                    wz = w_floor_at(xw, nom_floor_hw)
                elif z <= z_hopper:
                    t = (z - z_floor) / (z_hopper - z_floor)
                    wz = w_floor_at(xw, nom_floor_hw) * (1 - t) + w_side_at(xw, z_hopper) * t
                elif z <= z_side_top:
                    wz = w_side_at(xw, z)
                else:
                    t = (z - z_side_top) / (z_deck_in - z_side_top)
                    wz = w_side_at(xw, z_side_top) * (1 - t) + min(hhw, w_side_at(xw, z_deck_in) - 0.4) * t
                prow, urow = [], []
                for ic in range(ncols + 1):
                    u = ic / ncols
                    y = (wz * (1.0 - 2.0 * u)) if in_sign < 0 else (wz * (2.0 * u - 1.0))
                    if z <= z_floor + 0.01:
                        xo = in_sign * 1.15
                    elif z <= z_stool + 0.01:
                        xo = in_sign * 0.25
                    else:
                        ph = (y / 1.8) % 1.0
                        wave = ph / 0.2 if ph < 0.2 else (1.0 if ph < 0.5 else (1.0 - (ph - 0.5) / 0.2 if ph < 0.7 else 0.0))
                        xo = in_sign * (0.12 + 0.48 * wave * min(1.0, max(0.0, (wz - abs(y)) / 1.2)))
                    prow.append((xw + xo, y, z))
                    urow.append((u, v))
                pts_b.append(prow)
                uvs_b.append(urow)
            create_uv_surface_obj(
                f"{tag}_{fkey}", h_empty, colls["02_Cargo_Holds"],
                ["Mat_Hold_Epoxy", "Mat_Hold_Stool", "Mat_Hold_Corrugation"],
                pts_b, uvs_b, flip_normal=False, mat_fn=lambda r, c: 1 if r == 0 else (2 if c % 4 in (1, 2) else 0),
                custom_props={"hold_id": hid, "face": fkey, "width_m": round(w_max * 2.0, 2), "height_m": hold_h},
            )

        build_bh("fore", x_fore, -1)
        build_bh("aft", x_aft, +1)

        # Hatch Coaming
        bm_c = bmesh.new()
        cz = z_deck + coaming_h * 0.5
        add_box(bm_c, (xc - hlen * 0.5, 0.0, cz), (0.50, hwid + 0.6, coaming_h), 0, bevel_w=0.04)
        add_box(bm_c, (xc + hlen * 0.5, 0.0, cz), (0.50, hwid + 0.6, coaming_h), 0, bevel_w=0.04)
        add_box(bm_c, (xc, hhw, cz), (hlen, 0.48, coaming_h), 0, bevel_w=0.04)
        add_box(bm_c, (xc, -hhw, cz), (hlen, 0.48, coaming_h), 0, bevel_w=0.04)
        bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
        m_c = bpy.data.meshes.new(f"{tag}_coaming")
        bm_c.to_mesh(m_c)
        bm_c.free()
        m_c.materials.append(bpy.data.materials["Mat_Coaming_Red"])
        o_c = bpy.data.objects.new(f"{tag}_coaming", m_c)
        colls["02_Cargo_Holds"].objects.link(o_c)
        o_c.parent = h_empty

        # Articulated 4-panel folding Hatch Cover + keyframed wave animation (Frames 1..120)
        hc_root = bpy.data.objects.new(f"HatchCover_{hid:02d}", None)
        hc_root["hold_id"] = hid
        colls["03_Hatch_Covers"].objects.link(hc_root)
        hc_root.parent = ship_root
        pL = hlen / 4.0

        def make_panel(pname, parent, loc, x_dir):
            bm = bmesh.new()
            add_box(bm, (x_dir * pL * 0.5, 0.0, 0.22), (pL - 0.08, hwid + 0.22, 0.44), 0, bevel_w=0.04)
            ry = -hwid * 0.4
            while ry <= hwid * 0.4 + 0.01:
                add_box(bm, (x_dir * pL * 0.5, ry, 0.50), (pL - 0.36, 0.42, 0.14), 1, bevel_w=0.02)
                ry += 2.4
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            mesh = bpy.data.meshes.new(pname)
            bm.to_mesh(mesh)
            bm.free()
            for mn in ("Mat_Hatch_Cover", "Mat_Hatch_Rib"):
                mesh.materials.append(bpy.data.materials[mn])
            obj = bpy.data.objects.new(pname, mesh)
            obj.location = loc
            colls["03_Hatch_Covers"].objects.link(obj)
            obj.parent = parent
            return obj

        aft_p1 = make_panel(f"Hatch_{hid:02d}_Aft_P1", hc_root, (xc - hlen * 0.5, 0.0, z_hinge), +1)
        aft_p2 = make_panel(f"Hatch_{hid:02d}_Aft_P2", aft_p1, (pL, 0.0, 0.0), +1)
        fore_p1 = make_panel(f"Hatch_{hid:02d}_Fore_P1", hc_root, (xc + hlen * 0.5, 0.0, z_hinge), -1)
        fore_p2 = make_panel(f"Hatch_{hid:02d}_Fore_P2", fore_p1, (-pL, 0.0, 0.0), -1)

        step_fr = min(4, max(1, 32 // max(1, len(holds_in))))
        stagger = (hid - 1) * step_fr
        key_profile = [(1, 0.0), (20, 0.0), (24 + stagger, 0.0), (min(88, 52 + stagger), 1.0), (90, 1.0), (120, 0.0)]
        for pobj, mult in ((aft_p1, -1.0), (aft_p2, 2.0), (fore_p1, 1.0), (fore_p2, -2.0)):
            pobj.rotation_mode = "QUATERNION"
            for fr, t in key_profile:
                pobj.rotation_quaternion = Matrix.Rotation(mult * MAX_RAD * t, 4, "Y").to_quaternion()
                pobj.keyframe_insert(data_path="rotation_quaternion", frame=fr)
            moving_objs.append(pobj)

        # Record manifest hold entry (glTF Y-up bboxes)
        bpy.context.view_layer.update()
        surf_list = []
        for fname in ("floor", "fore", "aft", "port", "starboard", "hopper_port", "hopper_starboard", "topside_port", "topside_starboard"):
            so = bpy.data.objects[f"{tag}_{fname}"]
            bb_gltf = [(p.x, p.z, -p.y) for p in (so.matrix_world @ Vector(c) for c in so.bound_box)]
            surf_list.append({
                "mesh_name": so.name,
                "face": fname,
                "uv_convention": "u in [0,1] left->right, v in [0,1] bottom->top (floor: top=fore)",
                "width_m": float(so.get("width_m", 0.0)),
                "height_m": float(so.get("height_m", 0.0)),
                "gltf_bbox_min": [round(min(p[i] for p in bb_gltf), 3) for i in range(3)],
                "gltf_bbox_max": [round(max(p[i] for p in bb_gltf), 3) for i in range(3)],
            })
        manifest_holds.append({
            "hold_id": hid,
            "node_name": tag,
            "name": h["name"],
            "position": h.get("position", f"Hầm {hid}"),
            "x_aft_m": x_aft,
            "x_fore_m": x_fore,
            "tank_top_length_m": float(h["tank_top_length_m"]),
            "tank_top_width_m": float(h["tank_top_width_m"]),
            "height_m": hold_h,
            "hatch_length_m": hlen,
            "hatch_width_m": hwid,
            "volume_m3": float(h["volume_m3"]),
            "inspectable_surfaces": surf_list,
        })

    # 3. SUPERSTRUCTURE, FUNNEL & OPTIONAL CRANES
    bm_sup = bmesh.new()
    sup_x = -half_l + (half_l + x_cargo_aft) * 0.56
    for ti in range(5):
        tz = z_deck + 1.8 + ti * 3.2
        tl = max(9.0, 15.0 - ti * 1.2)
        tw = beam * (0.82 if ti == 4 else max(0.58, 0.76 - ti * 0.04))
        add_box(bm_sup, (sup_x, 0.0, tz), (tl, tw, 3.1), 0, bevel_w=0.12)
        add_box(bm_sup, (sup_x, 0.0, tz - 1.48), (tl + 1.4, tw + 1.4, 0.24), 1, bevel_w=0.04)
        if ti == 4:
            add_box(bm_sup, (sup_x + tl * 0.5 + 0.06, 0.0, tz + 0.3), (0.12, tw - 1.6, 1.35), 4, bevel_w=0.02)
            add_box(bm_sup, (sup_x, 0.0, tz + 1.72), (tl + 0.4, tw + 0.4, 0.36), 2, bevel_w=0.05)
            add_cyl(bm_sup, (sup_x + 0.6, 0.0, tz + 1.8), (sup_x + 0.6, 0.0, tz + 9.0), 0.42, 0.16, 10, 0)
            add_box(bm_sup, (sup_x + 0.6, 0.0, tz + 5.6), (0.45, 5.4, 0.28), 0, bevel_w=0.03)
    # Funnel
    fx = sup_x - 8.5
    add_box(bm_sup, (fx, 0.0, z_deck + 8.6), (6.6, 5.2, 8.8), 0, bevel_w=0.14)
    add_box(bm_sup, (fx, 0.0, z_deck + 15.0), (5.4, 4.2, 5.2), 3, bevel_w=0.16)
    add_box(bm_sup, (fx, 0.0, z_deck + 16.8), (5.58, 4.38, 0.95), 0, bevel_w=0.04)
    # Forecastle mast
    add_cyl(bm_sup, (half_l - 8.5, 0.0, max_hull_z(half_l - 8.5)), (half_l - 8.5, 0.0, max_hull_z(half_l - 8.5) + 10.0), 0.35, 0.16, 10, 0)
    bmesh.ops.recalc_face_normals(bm_sup, faces=bm_sup.faces)
    m_sup = bpy.data.meshes.new("Superstructure_And_Funnel")
    bm_sup.to_mesh(m_sup)
    bm_sup.free()
    for mn in ("Mat_PureWhite", "Mat_Deck_OxideRed", "Mat_CompassDeck_Green", "Mat_Funnel_Accent", "Mat_Bridge_Glass"):
        m_sup.materials.append(bpy.data.materials[mn])
    o_sup = bpy.data.objects.new("Superstructure_And_Funnel", m_sup)
    colls["04_Cranes_And_Superstructure"].objects.link(o_sup)
    o_sup.parent = ship_root

    # Optional deck cranes (e.g., 0 for gearless Panamax/Capesize, 2-4 for geared Coaster/Handysize/Supramax)
    boom_len = min(20.0, max(10.0, loa * 0.14))
    cr_scale = min(1.0, max(0.65, beam / 26.0))
    for idx, cr in enumerate(spec.get("cranes", []), start=1):
        bm_cr = bmesh.new()
        cx = float(cr["x"])
        add_cyl(bm_cr, (cx, 0.0, z_deck), (cx, 0.0, z_deck + 8.8 * cr_scale), 1.45 * cr_scale, 1.30 * cr_scale, 16, 0)
        add_box(bm_cr, (cx, 0.0, z_deck + 11.8 * cr_scale), (3.2 * cr_scale, 2.8 * cr_scale, 5.2 * cr_scale), 0, bevel_w=0.10)
        p_base = Vector((cx - 0.8 * cr_scale, 0.0, z_deck + 10.2 * cr_scale))
        p_tip = p_base + Vector((-boom_len, 0.0, 7.6 * cr_scale))
        add_beam(bm_cr, p_base, p_tip, 1.1 * cr_scale, 0.92 * cr_scale, 0, bevel_w=0.06)
        add_cyl(bm_cr, (cx, 0.0, z_deck + 14.4 * cr_scale), tuple(p_tip), 0.06, 0.06, 6, 1)
        bmesh.ops.recalc_face_normals(bm_cr, faces=bm_cr.faces)
        m_cr = bpy.data.meshes.new(f"Crane_{idx:02d}")
        bm_cr.to_mesh(m_cr)
        bm_cr.free()
        for mn in ("Mat_PureWhite", "Mat_DarkSteel"):
            m_cr.materials.append(bpy.data.materials[mn])
        o_cr = bpy.data.objects.new(f"Crane_{idx:02d}", m_cr)
        colls["04_Cranes_And_Superstructure"].objects.link(o_cr)
        o_cr.parent = ship_root

    # 4. EXPORT GLB + MANIFEST
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / f"{spec['id']}.blend"))

    bpy.ops.object.select_all(action="SELECT")
    gltf_props = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
    kwargs = {"filepath": str(out_dir / "model.glb"), "export_format": "GLB", "use_selection": True}
    for k, v in [
        ("export_yup", True), ("export_apply", False), ("export_extras", True),
        ("export_texcoords", True), ("export_normals", True), ("export_materials", "EXPORT"),
        ("export_animations", True), ("export_animation_mode", "SCENE"),
        ("export_force_sampling", True), ("export_frame_range", True),
        ("export_cameras", False), ("export_lights", False),
    ]:
        if k in gltf_props:
            kwargs[k] = v
    bpy.ops.export_scene.gltf(**kwargs)

    manifest = {
        "id": spec["id"],
        "name": spec["name"],
        "vessel_type": spec["vessel_type"],
        "model_file": "model.glb",
        "x_range": [round(-half_l - 2.0, 1), round(half_l + 6.0, 1)],
        "cutaway_zone": {"x_min": round(x_cargo_aft - 0.5, 2), "x_max": round(x_cargo_fore + 0.5, 2), "y_min": -0.3, "z_cut": 0.2},
        "cameras": {
            "overview": {"pos": [round(half_l * 1.28, 1), round(depth * 3.8, 1), round(half_l * 1.48, 1)], "target": [-2, round(depth * 0.35, 1), 0]},
            "bow":      {"pos": [round(half_l * 1.38, 1), round(depth * 1.8, 1), round(beam * 2.0, 1)], "target": [round(half_l * 0.52, 1), 4, 0]},
            "top":      {"pos": [0, round(loa * 0.95, 1), round(beam * 1.2, 1)], "target": [-2, 2, 0]},
            "port":     {"pos": [round(half_l * 1.25, 1), round(depth * 3.4, 1), round(-half_l * 1.45, 1)], "target": [-2, round(depth * 0.35, 1), 0]},
        },
        "vessel": {
            "name": spec["name"],
            "loa_m": loa,
            "beam_m": beam,
            "depth_m": depth,
            "draft_m": draft,
            "dwt": spec.get("dwt", 0),
            "cutaway_meshes": cutaway_meshes,
            "hatch_cover_meshes": [f"HatchCover_{int(h['hold_id']):02d}" for h in holds_in],
            "hatch_mechanism": {
                "type": "4-panel hydraulic folding hatch cover (alligator pair)",
                "animation_frames": {"start": 1, "end": 120, "all_closed_frame": 20, "all_open_frame": 90},
                "panels_per_hold": {
                    f"Hold_{int(h['hold_id']):02d}": [
                        f"Hatch_{int(h['hold_id']):02d}_Aft_P1",
                        f"Hatch_{int(h['hold_id']):02d}_Aft_P2",
                        f"Hatch_{int(h['hold_id']):02d}_Fore_P1",
                        f"Hatch_{int(h['hold_id']):02d}_Fore_P2",
                    ]
                    for h in holds_in
                },
            },
        },
        "holds": manifest_holds,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated ship package '{spec['id']}' -> {out_dir} ({len(manifest_holds)} holds)")


if __name__ == "__main__":
    args = parse_args()
    spec_data = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    build_ship(spec_data, Path(args.out), save_blend=args.save_blend)
