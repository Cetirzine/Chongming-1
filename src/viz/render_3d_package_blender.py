"""Headless Blender 4.5.16 LTS Cycles 3D Exploded & Cutaway Renderer for Chongming-1 (CM1-DUV).

Run via:
  /Applications/Blender.app/Contents/MacOS/Blender --background --python src/viz/render_3d_package_blender.py

Reads exact chiplet, interposer, HBM3, and keepout dimensions dynamically from:
  - config/arch_spec.json
  - config/process_params.json
  - artifacts/layout/gds_drc_report.json

Outputs:
  - reports/figures/fig00_chongming1_3p5d_exploded_3d.png (1920x1080 isometric 3/4 hero shot)
  - reports/figures/fig00_chongming1_3p5d_ortho_cutaway.png (1920x1080 side cutaway view)
  - artifacts/layout/blender_3d_qa.json (mesh normals, manifold, and zero z-fighting audit)
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Vector


ROOT_DIR = Path(__file__).resolve().parents[2]
ARCH_SPEC_PATH = ROOT_DIR / "config" / "arch_spec.json"
PROCESS_PARAMS_PATH = ROOT_DIR / "config" / "process_params.json"
GDS_DRC_REPORT_PATH = ROOT_DIR / "artifacts" / "layout" / "gds_drc_report.json"

LAYOUT_DIR = ROOT_DIR / "artifacts" / "layout"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
GPU_LOCK_PATH = Path("/tmp/cm1_gpu_lease.lock")

# 1 Blender unit = 10.0 mm
MM = 0.1


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_bsdf_material(
    name: str,
    base_color: tuple[float, float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.35,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.1,
    ior: float = 1.45,
    specular_ior_level: float = 0.5,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    """Create a Blender 4.5-compatible Principled BSDF material."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = ior
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular_ior_level
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    if emission_color is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def add_box(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: bpy.types.Material,
    bevel: float = 0.0,
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create an outward-normal manifold rectangular box with optional clean bevel."""
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bevel,
            offset_type="OFFSET",
            segments=2,
            profile=0.5,
            affect="EDGES",
        )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(center)
    obj.data.materials.append(mat)
    target_col = collection or bpy.context.scene.collection
    target_col.objects.link(obj)
    return obj


def add_cylinder(
    name: str,
    center: tuple[float, float, float],
    radius: float,
    depth: float,
    mat: bpy.types.Material,
    segments: int = 24,
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(center)
    obj.rotation_euler = Euler(rotation_euler, "XYZ")
    obj.data.materials.append(mat)
    target_col = collection or bpy.context.scene.collection
    target_col.objects.link(obj)
    return obj


def add_merged_boxes(
    name: str,
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    mat: bpy.types.Material,
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create a single clean mesh containing many disjoint boxes (fast & zero-overlap)."""
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    for center, size in boxes:
        ret = bmesh.ops.create_cube(bm, size=1.0)
        verts = ret["verts"]
        bmesh.ops.scale(bm, vec=Vector(size), verts=verts)
        bmesh.ops.translate(bm, vec=Vector(center), verts=verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    target_col = collection or bpy.context.scene.collection
    target_col.objects.link(obj)
    return obj


def add_merged_spheres(
    name: str,
    centers: list[tuple[float, float, float]],
    radius: float,
    mat: bpy.types.Material,
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    for c in centers:
        ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius)
        bmesh.ops.translate(bm, vec=Vector(c), verts=ret["verts"])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    target_col = collection or bpy.context.scene.collection
    target_col.objects.link(obj)
    return obj


def build_chongming1_assembly(
    arch_cfg: dict[str, Any],
    process_cfg: dict[str, Any],
    gds_drc: dict[str, Any],
) -> tuple[list[tuple[str, tuple[float, float, float, float, float, float]]], dict[str, Any]]:
    """Construct the physically proportioned 3.5D exploded Chongming-1 assembly."""
    pkg_info = gds_drc["layouts"]["chongming1_package_3p5d"]
    rdl_w_mm = pkg_info["expected_width_um"] / 1000.0   # 68.000 mm
    rdl_h_mm = pkg_info["expected_height_um"] / 1000.0  # 47.947 mm
    cx_mm = rdl_w_mm * 0.5
    cy_mm = rdl_h_mm * 0.5

    logic_side_mm = math.sqrt(float(arch_cfg["topology"]["logic_die"]["area_mm2"]))  # 15.6525
    base_side_mm = math.sqrt(float(arch_cfg["topology"]["base_die"]["area_mm2"]))    # 16.7332
    hbm_w_mm = float(process_cfg["memory"]["cxmt_hbm3_8hi"]["stack_width_mm"])       # 11.0
    hbm_h_mm = float(process_cfg["memory"]["cxmt_hbm3_8hi"]["stack_height_mm"])      # 11.0
    keepout_mm = float(pkg_info["designed_hbm_keepout_mm"])                          # 2.650

    # Materials (Nature-grade refined studio palette)
    mat_bga_ball = make_bsdf_material("SnAgCu_Solder", (0.78, 0.80, 0.83, 1.0), metallic=0.96, roughness=0.16)
    mat_substrate = make_bsdf_material("ABF_Organic_Substrate", (0.04, 0.16, 0.14, 1.0), metallic=0.08, roughness=0.38, coat_weight=0.25)
    mat_sub_gold = make_bsdf_material("Substrate_Gold_Pads", (0.86, 0.67, 0.24, 1.0), metallic=0.95, roughness=0.22)
    mat_interposer = make_bsdf_material("XDFOI_B_RDL_Interposer", (0.64, 0.69, 0.74, 1.0), metallic=0.45, roughness=0.26, coat_weight=0.35)
    mat_sibridge = make_bsdf_material("Embedded_Si_Bridge", (0.88, 0.55, 0.14, 1.0), metallic=0.82, roughness=0.24)
    mat_keepout_strip = make_bsdf_material("Keepout_Marker_Red", (0.78, 0.16, 0.16, 1.0), metallic=0.10, roughness=0.45)

    mat_base_si = make_bsdf_material("SMIC_14nm_Base_Silicon", (0.06, 0.28, 0.34, 1.0), metallic=0.58, roughness=0.22, coat_weight=0.45)
    mat_sram_tile = make_bsdf_material("Base_14nm_6T_SRAM", (0.09, 0.54, 0.58, 1.0), metallic=0.48, roughness=0.20, coat_weight=0.35)
    mat_base_phy = make_bsdf_material("Base_HBM_UCIe_PHY", (0.82, 0.66, 0.28, 1.0), metallic=0.88, roughness=0.25)

    mat_cu_hb = make_bsdf_material("CoW_Cu_HybridBond", (0.85, 0.44, 0.24, 1.0), metallic=0.96, roughness=0.22)
    mat_cu_thermal = make_bsdf_material("Dummy_Cu_ThermalPillar", (0.94, 0.58, 0.30, 1.0), metallic=0.98, roughness=0.16)

    mat_logic_si = make_bsdf_material("SMIC_7nm_Logic_Silicon", (0.08, 0.13, 0.32, 1.0), metallic=0.65, roughness=0.18, coat_weight=0.55)
    mat_logic_hot = make_bsdf_material("Logic_MX_Core_Gold", (0.20, 0.38, 0.78, 1.0), metallic=0.62, roughness=0.22, coat_weight=0.30)
    mat_logic_cool = make_bsdf_material("Logic_Cool_L1_Teal", (0.48, 0.72, 0.88, 1.0), metallic=0.50, roughness=0.26)
    mat_logic_spare = make_bsdf_material("Logic_Shift2_Spare", (0.84, 0.22, 0.30, 1.0), metallic=0.52, roughness=0.24, coat_weight=0.35)

    mat_hbm_base = make_bsdf_material("HBM3_Base_Die", (0.16, 0.19, 0.24, 1.0), metallic=0.65, roughness=0.28)
    mat_hbm_dram = make_bsdf_material("HBM3_8Hi_DRAM_Tier", (0.26, 0.32, 0.40, 1.0), metallic=0.55, roughness=0.22, coat_weight=0.45)
    mat_hbm_bump = make_bsdf_material("HBM3_MicroBump_Line", (0.82, 0.84, 0.88, 1.0), metallic=0.92, roughness=0.20)

    mat_coldplate_housing = make_bsdf_material("DLC_Nickel_Copper_Housing", (0.76, 0.79, 0.82, 1.0), metallic=0.92, roughness=0.22)
    mat_coldplate_fins = make_bsdf_material("DLC_Copper_Microfins", (0.86, 0.45, 0.23, 1.0), metallic=0.96, roughness=0.18)
    mat_port_inlet = make_bsdf_material("Coolant_Inlet_Blue", (0.10, 0.44, 0.76, 1.0), metallic=0.72, roughness=0.26)
    mat_port_outlet = make_bsdf_material("Coolant_Outlet_Crimson", (0.78, 0.22, 0.18, 1.0), metallic=0.72, roughness=0.26)

    # Track major solid AABBs for zero z-fighting / zero coplanar overlap QA
    solid_aabbs: list[tuple[str, tuple[float, float, float, float, float, float]]] = []

    def record_box(obj_name: str, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> None:
        solid_aabbs.append(
            (obj_name, (cx - sx * 0.5, cy - sy * 0.5, cz - sz * 0.5, cx + sx * 0.5, cy + sy * 0.5, cz + sz * 0.5))
        )

    # ---- Tier 0: BGA Solder Ball Array (z in [0.00, 0.08]) ----
    sub_w = (rdl_w_mm + 10.0) * MM  # 78 mm
    sub_h = (rdl_h_mm + 8.0) * MM   # 55.95 mm
    ball_r = 0.036
    bga_centers: list[tuple[float, float, float]] = []
    nx_b, ny_b = 18, 13
    for ix in range(nx_b):
        for iy in range(ny_b):
            # Perimeter + dense grid (leave small center fiducial open)
            bx = -sub_w * 0.45 + ix * (sub_w * 0.90 / (nx_b - 1))
            by = -sub_h * 0.45 + iy * (sub_h * 0.90 / (ny_b - 1))
            bga_centers.append((bx, by, ball_r))
    add_merged_spheres("BGA_Solder_Balls", bga_centers, ball_r, mat_bga_ball)
    record_box("BGA_Solder_Balls", 0.0, 0.0, ball_r, sub_w * 0.92, sub_h * 0.92, 2.0 * ball_r)

    # ---- Tier 1: Organic ABF BGA Substrate (z in [0.085, 0.245]) ----
    z_sub_bot = 0.085
    sub_t = 0.160
    add_box("BGA_Organic_Substrate", (0.0, 0.0, z_sub_bot + sub_t * 0.5), (sub_w, sub_h, sub_t), mat_substrate, bevel=0.015)
    record_box("BGA_Organic_Substrate", 0.0, 0.0, z_sub_bot + sub_t * 0.5, sub_w, sub_h, sub_t)
    # Corner gold fiducials & MLCC decoupling capacitor strips sitting cleanly on substrate top (z = 0.248..0.278)
    cap_boxes = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for k in range(5):
                cap_boxes.append(((sx * (sub_w * 0.46), sy * (0.6 + k * 0.36), z_sub_bot + sub_t + 0.018), (0.14, 0.22, 0.032)))
    add_merged_boxes("Substrate_MLCC_Caps", cap_boxes, mat_sub_gold)
    record_box("Substrate_MLCC_Caps", 0.0, 0.0, z_sub_bot + sub_t + 0.018, sub_w * 0.95, sub_h * 0.92, 0.032)

    # ---- Tier 2: JCET XDFOI-B RDL Interposer + 4x Embedded Si-Bridges (z in [0.56, 0.68]) ----
    z_rdl_bot = 0.560
    rdl_t = 0.120
    rdl_w = rdl_w_mm * MM
    rdl_h = rdl_h_mm * MM
    add_box("XDFOI_B_RDL_Interposer", (0.0, 0.0, z_rdl_bot + rdl_t * 0.5), (rdl_w, rdl_h, rdl_t), mat_interposer, bevel=0.012)
    record_box("XDFOI_B_RDL_Interposer", 0.0, 0.0, z_rdl_bot + rdl_t * 0.5, rdl_w, rdl_h, rdl_t)

    # 4x Embedded Si-Bridges raised slightly on top surface of RDL (z in [0.684, 0.706])
    br_boxes = []
    for (x0, y0, x1, y1) in pkg_info["bridge_boxes_mm"]:
        bx = ((x0 + x1) * 0.5 - cx_mm) * MM
        by = ((y0 + y1) * 0.5 - cy_mm) * MM
        br_boxes.append(((bx, by, z_rdl_bot + rdl_t + 0.014), ((x1 - x0) * MM, (y1 - y0) * MM, 0.022)))
    add_merged_boxes("XDFOI_B_Embedded_SiBridges", br_boxes, mat_sibridge)
    record_box("XDFOI_B_Embedded_SiBridges", 0.0, 0.0, z_rdl_bot + rdl_t + 0.014, rdl_w * 0.55, rdl_h * 0.55, 0.022)

    # Subtle red keepout marker rails on interposer surface between Base-quad and HBM3 (z in [0.684, 0.694])
    bxs = pkg_info["base_boxes_mm"]
    qx0_mm = min(b[0] for b in bxs)
    qx1_mm = max(b[2] for b in bxs)
    qy0_mm = min(b[1] for b in bxs)
    qy1_mm = max(b[3] for b in bxs)
    ko_strip_w = 0.030
    ko_boxes = [
        (((qx0_mm - keepout_mm * 0.5 - cx_mm) * MM, 0.0, z_rdl_bot + rdl_t + 0.008), (ko_strip_w, (qy1_mm - qy0_mm) * MM, 0.010)),
        (((qx1_mm + keepout_mm * 0.5 - cx_mm) * MM, 0.0, z_rdl_bot + rdl_t + 0.008), (ko_strip_w, (qy1_mm - qy0_mm) * MM, 0.010)),
    ]
    add_merged_boxes("HBM3_Thermal_Keepout_Markers", ko_boxes, mat_keepout_strip)

    # ---- Tier 2B: 4x Lateral CXMT 8-Hi HBM3 Stacks (z in [0.715, 1.560]) ----
    # Positioned strictly outside >= 2.500 mm keepout, sitting above the interposer with 8 visible DRAM tiers!
    z_hbm_start = 0.715
    hbm_base_h = 0.070
    tier_h = 0.078
    bump_h = 0.016
    tier_gap = 0.004
    for idx, (hx0, hy0, hx1, hy1) in enumerate(pkg_info["hbm_boxes_mm"]):
        hcx = ((hx0 + hx1) * 0.5 - cx_mm) * MM
        hcy = ((hy0 + hy1) * 0.5 - cy_mm) * MM
        hw = (hx1 - hx0) * MM
        hh = (hy1 - hy0) * MM
        # Base logic buffer die
        add_box(f"HBM3_{idx}_BaseDie", (hcx, hcy, z_hbm_start + hbm_base_h * 0.5), (hw, hh, hbm_base_h), mat_hbm_base, bevel=0.008)
        z_cur = z_hbm_start + hbm_base_h + tier_gap
        dram_boxes = []
        bump_boxes = []
        for t in range(8):
            bump_boxes.append(((hcx, hcy, z_cur + bump_h * 0.5), (hw * 0.94, hh * 0.94, bump_h)))
            z_cur += bump_h + tier_gap
            dram_boxes.append(((hcx, hcy, z_cur + tier_h * 0.5), (hw * 0.985, hh * 0.985, tier_h)))
            z_cur += tier_h + tier_gap
        add_merged_boxes(f"HBM3_{idx}_MicroBumps", bump_boxes, mat_hbm_bump)
        add_merged_boxes(f"HBM3_{idx}_8Hi_DRAM", dram_boxes, mat_hbm_dram)
        record_box(f"HBM3_Stack_{idx}", hcx, hcy, (z_hbm_start + z_cur) * 0.5, hw, hh, z_cur - z_hbm_start)

    # ---- Tier 3: 4x SMIC 14nm Active-SRAM Base-BOTTOM Dies (z in [1.06, 1.21]) ----
    z_base_bot = 1.060
    base_t = 0.140
    base_sram_boxes = []
    base_phy_boxes = []
    for idx, (bx0, by0, bx1, by1) in enumerate(bxs):
        bcx = ((bx0 + bx1) * 0.5 - cx_mm) * MM
        bcy = ((by0 + by1) * 0.5 - cy_mm) * MM
        bsw = (bx1 - bx0) * MM
        bsh = (by1 - by0) * MM
        add_box(f"BaseDie_14nm_{idx}", (bcx, bcy, z_base_bot + base_t * 0.5), (bsw, bsh, base_t), mat_base_si, bevel=0.010)
        record_box(f"BaseDie_14nm_{idx}", bcx, bcy, z_base_bot + base_t * 0.5, bsw, bsh, base_t)

        # Raised 6T SRAM array banks (4x4 visual macro groups) on top surface of 14nm Base die
        sram_z = z_base_bot + base_t + 0.010
        inner_s = bsw * 0.68
        step = inner_s / 4.0
        for r in range(4):
            for c in range(4):
                sx = bcx - inner_s * 0.5 + (c + 0.5) * step
                sy = bcy - inner_s * 0.5 + (r + 0.5) * step
                base_sram_boxes.append(((sx, sy, sram_z), (step * 0.80, step * 0.80, 0.014)))
        # Perimeter PHY / UCIe gold shoreline strips
        off = bsw * 0.43
        base_phy_boxes.append(((bcx - off, bcy, sram_z), (bsw * 0.08, bsh * 0.68, 0.014)))
        base_phy_boxes.append(((bcx + off, bcy, sram_z), (bsw * 0.08, bsh * 0.68, 0.014)))
        base_phy_boxes.append(((bcx, bcy - off, sram_z), (bsw * 0.68, bsh * 0.08, 0.014)))
        base_phy_boxes.append(((bcx, bcy + off, sram_z), (bsw * 0.68, bsh * 0.08, 0.014)))

    add_merged_boxes("Base_14nm_SRAM_Arrays", base_sram_boxes, mat_sram_tile)
    add_merged_boxes("Base_14nm_PHY_Shorelines", base_phy_boxes, mat_base_phy)

    # ---- Tier 4: CoW 6 um Cu-Cu Hybrid-Bond Micro-Pillar + Dummy Cu Thermal Pillars (z in [1.38, 1.54]) ----
    z_hb_bot = 1.380
    hb_h = 0.155
    hb_sig_boxes = []
    hb_thm_boxes = []
    for idx, (lx0, ly0, lx1, ly1) in enumerate(pkg_info["logic_boxes_mm"]):
        lcx = ((lx0 + lx1) * 0.5 - cx_mm) * MM
        lcy = ((ly0 + ly1) * 0.5 - cy_mm) * MM
        lsw = (lx1 - lx0) * MM
        lsh = (ly1 - ly0) * MM
        # Representative 8x8 copper micro-pillar array: denser dummy Cu thermal pillars on cool checkerboard zones
        n_p = 8
        span = lsw * 0.84
        p_step = span / (n_p - 1)
        for r in range(n_p):
            for c in range(n_p):
                px = lcx - span * 0.5 + c * p_step
                py = lcy - span * 0.5 + r * p_step
                if (r + c) % 2 == 1:
                    # Dummy Cu thermal pillar cluster (larger thermal conductance path)
                    hb_thm_boxes.append(((px, py, z_hb_bot + hb_h * 0.5), (0.068, 0.068, hb_h)))
                else:
                    # CoW Cu-Cu vertical signal/power hybrid bond pillar
                    hb_sig_boxes.append(((px, py, z_hb_bot + hb_h * 0.5), (0.044, 0.044, hb_h)))
        record_box(f"Cu_HybridBond_Array_{idx}", lcx, lcy, z_hb_bot + hb_h * 0.5, lsw * 0.90, lsh * 0.90, hb_h)

    add_merged_boxes("CoW_Cu_HybridBond_Pillars", hb_sig_boxes, mat_cu_hb)
    add_merged_boxes("Dummy_Cu_Thermal_Pillars", hb_thm_boxes, mat_cu_thermal)

    # ---- Tier 5: 4x SMIC 7nm DUV Logic-TOP Chiplets (z in [1.74, 1.90]) ----
    z_logic_bot = 1.740
    logic_t = 0.150
    hot_tiles = []
    cool_tiles = []
    spare_tiles = []
    for idx, (lx0, ly0, lx1, ly1) in enumerate(pkg_info["logic_boxes_mm"]):
        lcx = ((lx0 + lx1) * 0.5 - cx_mm) * MM
        lcy = ((ly0 + ly1) * 0.5 - cy_mm) * MM
        lsw = (lx1 - lx0) * MM
        lsh = (ly1 - ly0) * MM
        add_box(f"LogicDie_7nm_{idx}", (lcx, lcy, z_logic_bot + logic_t * 0.5), (lsw, lsh, logic_t), mat_logic_si, bevel=0.010)
        record_box(f"LogicDie_7nm_{idx}", lcx, lcy, z_logic_bot + logic_t * 0.5, lsw, lsh, logic_t)

        # 6x6 = 36 physical MX-Cores in Static Checkerboard (2x(18->16) Shift-2 spares highlighted!)
        tz = z_logic_bot + logic_t + 0.012
        margin = lsw * 0.075
        usable = lsw - 2.0 * margin
        cell_s = usable / 6.0
        for r in range(6):
            for c in range(6):
                tx = lcx - usable * 0.5 + (c + 0.5) * cell_s
                ty = lcy - usable * 0.5 + (r + 0.5) * cell_s
                is_spare = (r == 5 and c in (2, 5)) or (r == 0 and c in (2, 5)) if False else (r == 5 and c in (1, 2, 4, 5))
                # Exact 4 spares per die (2 per quadrant: top-right 2 cores of Q0 & Q1)
                is_spare = (r == 5 and c in (1, 2, 4, 5))
                if is_spare:
                    spare_tiles.append(((tx, ty, tz), (cell_s * 0.80, cell_s * 0.80, 0.018)))
                elif (r + c) % 2 == 0:
                    hot_tiles.append(((tx, ty, tz), (cell_s * 0.80, cell_s * 0.80, 0.018)))
                else:
                    cool_tiles.append(((tx, ty, tz), (cell_s * 0.80, cell_s * 0.80, 0.018)))

    add_merged_boxes("Logic_7nm_Hot_MX_Cores", hot_tiles, mat_logic_hot)
    add_merged_boxes("Logic_7nm_Cool_L1_Cu_Strips", cool_tiles, mat_logic_cool)
    add_merged_boxes("Logic_7nm_Shift2_Spare_Cores", spare_tiles, mat_logic_spare)

    # ---- Tier 6: Cutaway Direct-to-Chip Liquid Cold Plate (DLC) Microfin Manifold (z in [2.72, 3.26]) ----
    z_cp_bot = 2.720
    cp_w = (rdl_w_mm - 2.0) * MM  # 66.0 mm (covers quad + HBM3 lid envelope)
    cp_h = (rdl_h_mm - 2.0) * MM  # 45.95 mm
    baseplate_t = 0.085
    fin_h = 0.250
    lid_t = 0.095

    # Copper baseplate directly facing Logic-TOP chiplets (cutaway front-right quadrant open to reveal microfins)
    add_box("DLC_ColdPlate_Baseplate", (0.0, 0.0, z_cp_bot + baseplate_t * 0.5), (cp_w, cp_h, baseplate_t), mat_coldplate_fins, bevel=0.010)
    record_box("DLC_ColdPlate_Baseplate", 0.0, 0.0, z_cp_bot + baseplate_t * 0.5, cp_w, cp_h, baseplate_t)

    # Precision copper microfin array above the 2x2 compute quad (z in [z_cp_bot+baseplate_t+0.004, ...])
    z_fin_c = z_cp_bot + baseplate_t + 0.004 + fin_h * 0.5
    fin_boxes = []
    n_fins = 26
    fin_span_y = cp_h * 0.78
    fin_len_x = cp_w * 0.82
    fin_thick = 0.048
    for i in range(n_fins):
        fy = -fin_span_y * 0.5 + i * (fin_span_y / (n_fins - 1))
        fin_boxes.append(((0.0, fy, z_fin_c), (fin_len_x, fin_thick, fin_h)))
    add_merged_boxes("DLC_Copper_Microfins", fin_boxes, mat_coldplate_fins)
    record_box("DLC_Copper_Microfins", 0.0, 0.0, z_fin_c, fin_len_x, fin_span_y, fin_h)

    # Cutaway manifold side walls (West, North, and partial East — leaving South-Front open for cutaway visibility!)
    wall_h = fin_h + 0.030
    wall_t = 0.220
    z_wall_c = z_cp_bot + baseplate_t + 0.004 + wall_h * 0.5
    add_box("DLC_Wall_North", (0.0, cp_h * 0.5 - wall_t * 0.5, z_wall_c), (cp_w, wall_t, wall_h), mat_coldplate_housing, bevel=0.008)
    add_box("DLC_Wall_West", (-cp_w * 0.5 + wall_t * 0.5, 0.0, z_wall_c), (wall_t, cp_h - 2.0 * wall_t - 0.01, wall_h), mat_coldplate_housing, bevel=0.008)
    add_box("DLC_Wall_East_Rear", (cp_w * 0.5 - wall_t * 0.5, cp_h * 0.22, z_wall_c), (wall_t, cp_h * 0.42, wall_h), mat_coldplate_housing, bevel=0.008)

    # Cutaway top cover (covers rear/left 52% of cold plate so front microfins & Logic-TOP remain dramatically visible!)
    z_lid_c = z_cp_bot + baseplate_t + 0.008 + wall_h + lid_t * 0.5
    add_box("DLC_Cutaway_TopLid", (-cp_w * 0.16, cp_h * 0.20, z_lid_c), (cp_w * 0.68, cp_h * 0.60, lid_t), mat_coldplate_housing, bevel=0.012)
    record_box("DLC_Cutaway_TopLid", -cp_w * 0.16, cp_h * 0.20, z_lid_c, cp_w * 0.68, cp_h * 0.60, lid_t)

    # Coolant inlet (blue) & outlet (crimson) ports on cutaway top lid (smooth 48-segment cylinders)
    port_z = z_lid_c + lid_t * 0.5 + 0.165
    add_cylinder("DLC_Coolant_Inlet", (-cp_w * 0.28, cp_h * 0.24, port_z), radius=0.17, depth=0.32, mat=mat_port_inlet, segments=48)
    add_cylinder("DLC_Coolant_Outlet", (-cp_w * 0.06, cp_h * 0.24, port_z), radius=0.17, depth=0.32, mat=mat_port_outlet, segments=48)

    # Soft studio cyclorama floor plane below BGA balls (z = -0.025)
    mat_floor = make_bsdf_material("Studio_Floor_Matte", (0.95, 0.96, 0.98, 1.0), metallic=0.0, roughness=0.88)
    add_box("Studio_Floor", (0.0, 0.0, -0.055), (40.0, 40.0, 0.05), mat_floor)

    meta = {
        "scale_mm_per_blender_unit": 10.0,
        "rdl_mm": [round(rdl_w_mm, 3), round(rdl_h_mm, 3)],
        "logic_die_mm": round(logic_side_mm, 4),
        "base_die_mm": round(base_side_mm, 4),
        "hbm_stack_mm": [hbm_w_mm, hbm_h_mm],
        "hbm_keepout_mm": keepout_mm,
        "hbm_dram_tiers": 8,
        "dlc_microfins_count": n_fins,
    }
    return solid_aabbs, meta


def setup_studio_lighting_and_world(scene: bpy.types.Scene) -> None:
    """Clean bright Nature-figure studio 3-point lighting with soft light-grey/white world."""
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.94, 0.955, 0.975, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    def add_area_light(name: str, loc: tuple[float, float, float], target: tuple[float, float, float], energy: float, size: float, color: tuple[float, float, float]) -> None:
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.location = Vector(loc)
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)

    # Key softbox (front-left warm-neutral)
    add_area_light("Studio_Key_Light", (-8.0, -9.0, 10.5), (0.0, 0.0, 1.2), energy=1400.0, size=6.5, color=(1.0, 0.985, 0.96))
    # Fill softbox (front-right cool-neutral)
    add_area_light("Studio_Fill_Light", (9.5, -6.5, 7.0), (0.0, 0.0, 1.2), energy=750.0, size=7.5, color=(0.94, 0.97, 1.0))
    # Rim/Backlight (rear-top crisp specular highlights on copper & silicon edges)
    add_area_light("Studio_Rim_Light", (2.0, 10.0, 8.5), (0.0, 0.0, 1.3), energy=950.0, size=5.5, color=(0.98, 0.99, 1.0))


def configure_cycles_render(scene: bpy.types.Scene, samples: int = 72) -> str:
    """Configure Blender 4.5 Cycles with METAL GPU first, falling back cleanly to CPU + OIDN."""
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = False

    # Tone mapping: AgX (Blender 4.5 default) with clean punchy contrast for publication white background
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = 0.12

    # Try Apple Silicon Metal GPU first
    backend_used = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        gpu_enabled = False
        for dev in prefs.devices:
            if dev.type == "METAL":
                dev.use = True
                gpu_enabled = True
            else:
                dev.use = False
        if gpu_enabled:
            scene.cycles.device = "GPU"
            backend_used = "METAL_GPU"
    except Exception as exc:
        print(f"[Blender] Metal GPU init failed ({exc}); falling back to CPU Cycles.")
        scene.cycles.device = "CPU"
        backend_used = "CPU"
    return backend_used


def run_mesh_qa(
    solid_aabbs: list[tuple[str, tuple[float, float, float, float, float, float]]]
) -> dict[str, Any]:
    """Audit all scene meshes for outward normals (positive signed volume) and zero z-fighting."""
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    inverted_normals_objs: list[str] = []
    non_manifold_edges_total = 0
    total_polys = 0

    for obj in mesh_objs:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        total_polys += len(bm.faces)
        vol = bm.calc_volume(signed=True)
        if vol <= 0.0:
            inverted_normals_objs.append(obj.name)
        non_manifold_edges_total += sum(1 for e in bm.edges if not e.is_manifold)
        bm.free()

    # Check pairwise AABB overlaps across major distinct architectural solids
    z_fighting_pairs: list[list[str]] = []
    eps = 1e-4
    for i in range(len(solid_aabbs)):
        n1, a = solid_aabbs[i]
        for j in range(i + 1, len(solid_aabbs)):
            n2, b = solid_aabbs[j]
            ix = min(a[3], b[3]) - max(a[0], b[0])
            iy = min(a[4], b[4]) - max(a[1], b[1])
            iz = min(a[5], b[5]) - max(a[2], b[2])
            if ix > eps and iy > eps and iz > eps:
                z_fighting_pairs.append([n1, n2])

    return {
        "mesh_object_count": len(mesh_objs),
        "total_polygons": int(total_polys),
        "inverted_normals_count": len(inverted_normals_objs),
        "inverted_normals_objects": inverted_normals_objs,
        "non_manifold_edges_count": int(non_manifold_edges_total),
        "coplanar_z_fighting_overlap_count": len(z_fighting_pairs),
        "coplanar_z_fighting_pairs": z_fighting_pairs,
        "mesh_qa_pass": bool(len(inverted_normals_objs) == 0 and len(z_fighting_pairs) == 0 and non_manifold_edges_total == 0),
    }


def create_aimed_camera(
    scene: bpy.types.Scene,
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    ortho: bool = False,
    lens_mm: float = 55.0,
    ortho_scale: float = 8.6,
) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new(name=name)
    if ortho:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
    else:
        cam_data.type = "PERSP"
        cam_data.lens = lens_mm
    cam_data.clip_start = 0.05
    cam_data.clip_end = 200.0
    cam_obj = bpy.data.objects.new(name, cam_data)
    cam_obj.location = Vector(location)
    direction = Vector(target) - Vector(location)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_obj)
    return cam_obj


def main() -> None:
    arch_cfg = load_json(ARCH_SPEC_PATH)
    process_cfg = load_json(PROCESS_PARAMS_PATH)
    gds_drc = load_json(GDS_DRC_REPORT_PATH)

    clear_scene()
    scene = bpy.context.scene
    solid_aabbs, geom_meta = build_chongming1_assembly(arch_cfg, process_cfg, gds_drc)
    setup_studio_lighting_and_world(scene)
    qa_report = run_mesh_qa(solid_aabbs)

    # View 1: Isometric 3/4 Exploded Hero Shot (generous studio framing, full visibility of 7nm Logic-TOP)
    cam_iso = create_aimed_camera(
        scene,
        "Cam_Iso_Exploded",
        location=(9.8, -11.0, 7.8),
        target=(0.0, 0.0, 1.56),
        ortho=False,
        lens_mm=52.0,
    )
    # View 2: Clean Elevated Side Orthographic Cutaway (shows vertical heat removal + lateral HBM keepout!)
    cam_ortho = create_aimed_camera(
        scene,
        "Cam_Ortho_Cutaway",
        location=(0.0, -14.5, 3.35),
        target=(0.0, 0.0, 1.62),
        ortho=True,
        ortho_scale=9.1,
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    LAYOUT_DIR.mkdir(parents=True, exist_ok=True)
    out_iso = FIGURES_DIR / "fig00_chongming1_3p5d_exploded_3d.png"
    out_ortho = FIGURES_DIR / "fig00_chongming1_3p5d_ortho_cutaway.png"

    backend_used = configure_cycles_render(scene, samples=72)
    t0 = time.time()

    # Acquire exclusive GPU lease around Cycles rendering
    with GPU_LOCK_PATH.open("w") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            for cam, out_path in ((cam_iso, out_iso), (cam_ortho, out_ortho)):
                scene.camera = cam
                scene.render.filepath = str(out_path)
                try:
                    bpy.ops.render.render(write_still=True)
                except RuntimeError as exc:
                    if backend_used == "METAL_GPU":
                        print(f"[Blender] Metal render error ({exc}); retrying with CPU Cycles.")
                        scene.cycles.device = "CPU"
                        backend_used = "CPU_FALLBACK"
                        bpy.ops.render.render(write_still=True)
                    else:
                        raise
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    elapsed_s = round(time.time() - t0, 2)
    qa_payload = {
        "schema_version": "0.1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "blender_version": bpy.app.version_string,
        "cycles_backend": backend_used,
        "samples": int(scene.cycles.samples),
        "resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
        "render_wall_time_sec": elapsed_s,
        "geometry_meta": geom_meta,
        "mesh_qa": qa_report,
        "outputs": [
            str(out_iso.relative_to(ROOT_DIR)),
            str(out_ortho.relative_to(ROOT_DIR)),
        ],
    }
    qa_path = LAYOUT_DIR / "blender_3d_qa.json"
    qa_path.write_text(json.dumps(qa_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[Blender 3D QA] backend={backend_used} | wall={elapsed_s}s | "
        f"mesh_qa_pass={qa_report['mesh_qa_pass']} | "
        f"objs={qa_report['mesh_object_count']} polys={qa_report['total_polygons']} "
        f"inv_norm={qa_report['inverted_normals_count']} zfight={qa_report['coplanar_z_fighting_overlap_count']}"
    )
    if not qa_report["mesh_qa_pass"]:
        raise SystemExit(f"Blender 3D Mesh QA FAILED: {qa_report}")


if __name__ == "__main__":
    main()
