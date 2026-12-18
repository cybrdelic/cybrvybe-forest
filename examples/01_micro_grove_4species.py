"""Example 01 — 4-Species Sierra Micro-Grove GLB Assembler + Live/Headless RT Render.

Builds a lightweight standalone 4-species micro-grove glTF 2.0 (.glb) using
cybrvybe-forest's own `builder/glb_writer.py` and native 2K `simulature` barks
(`ponderosa_pine`, `incense_cedar`, `black_oak`, `white_alder`), then renders it
with `cybrvybe_forest.exe --gltf` (headless PNG by default, or live RT window with
`--interactive`).
"""
from __future__ import annotations

import argparse
import io
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER_DIR = REPO_ROOT / "builder"
OUT_DIR = Path(__file__).resolve().parent / "out"
sys.path.insert(0, str(BUILDER_DIR))

from glb_writer import write_glb  # noqa: E402
from mesh_builder import MeshBuilder, compute_smooth_normals, png_bytes_from_img  # noqa: E402

SPECIES_SPECS = [
    # (slug, x_pos, radius_base, height_m, crown_rgb)
    ("ponderosa_pine", -3.3, 0.38, 6.2, (0.14, 0.28, 0.11)),
    ("incense_cedar",  -1.1, 0.34, 5.8, (0.11, 0.25, 0.09)),
    ("black_oak",       1.1, 0.32, 4.9, (0.19, 0.32, 0.10)),
    ("white_alder",     3.3, 0.24, 5.2, (0.24, 0.38, 0.14)),
]


def _find_forest_exe() -> Path:
    for cand in (
        REPO_ROOT / "build-release" / "cybrvybe_forest.exe",
        REPO_ROOT / "build" / "Release" / "cybrvybe_forest.exe",
        REPO_ROOT / "build" / "cybrvybe_forest.exe",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("cybrvybe_forest.exe not found under build-release/ or build/")


def _load_or_synth_bark_pngs(species: str) -> tuple[bytes, bytes, bytes]:
    bark_dir = REPO_ROOT / "assets" / "simulature_forest" / "bark_v26" / species
    if (bark_dir / "basecolor.png").is_file():
        alb = Image.open(bark_dir / "basecolor.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        nrm = Image.open(bark_dir / "normalGL.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        rgh = np.asarray(Image.open(bark_dir / "roughness.png").convert("L").resize((512, 512)), dtype=np.uint8)
        ao = np.asarray(Image.open(bark_dir / "ao.png").convert("L").resize((512, 512)), dtype=np.uint8)
    else:
        from simulature.matter.bark import BarkRecipe, generate_bark_pbr
        with tempfile.TemporaryDirectory(prefix=f"grove_{species}_") as td:
            d = Path(td)
            generate_bark_pbr(BarkRecipe(species=species, res=512, seed=404), d)
            alb = Image.open(d / "basecolor.png").convert("RGB")
            nrm = Image.open(d / "normalGL.png").convert("RGB")
            rgh = np.asarray(Image.open(d / "roughness.png").convert("L"), dtype=np.uint8)
            ao = np.asarray(Image.open(d / "ao.png").convert("L"), dtype=np.uint8)
    mr = Image.fromarray(np.stack([ao, rgh, np.zeros_like(ao)], axis=-1), mode="RGB")
    return png_bytes_from_img(alb), png_bytes_from_img(nrm), png_bytes_from_img(mr)


def _add_tapered_trunk(mb: MeshBuilder, cx: float, cz: float, r_base: float, height: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_seg, n_rings = 24, 16
    verts, uvs, tris = [], [], []
    for ri in range(n_rings + 1):
        v = ri / float(n_rings)
        y = v * height
        flare = 1.0 + 0.38 * math.exp(-v * 9.0)
        r = r_base * flare * (1.0 - 0.58 * v)
        lean_x = 0.08 * math.sin(v * 2.6 + seed)
        for si in range(n_seg + 1):
            u = si / float(n_seg)
            ang = u * 2.0 * math.pi
            flute = 1.0 + 0.07 * math.cos(5.0 * ang + seed) * math.exp(-v * 5.0)
            rr = r * flute * (1.0 + float(rng.uniform(-0.015, 0.015)))
            verts.append([cx + lean_x + rr * math.cos(ang), y, cz + rr * math.sin(ang)])
            uvs.append([u * 2.0, v * 3.5])
    stride = n_seg + 1
    for ri in range(n_rings):
        for si in range(n_seg):
            a = ri * stride + si
            b = a + 1
            c = a + stride
            d = c + 1
            tris.extend([a, c, b, b, c, d])
    P = np.asarray(verts, dtype=np.float32)
    U = np.asarray(uvs, dtype=np.float32)
    I = np.asarray(tris, dtype=np.uint32)
    N = compute_smooth_normals(P, I)
    mb.add_chunk(P, N, U, I)


def _add_crown_cluster(mb: MeshBuilder, cx: float, base_y: float, cz: float, rad: float, height: float) -> None:
    # Layered organic crown lobes (UV spheres) for clean silhouette
    lobes = [
        (0.0, 0.0, 0.0, rad, height * 0.52),
        (rad * 0.45, height * 0.20, rad * 0.25, rad * 0.72, height * 0.40),
        (-rad * 0.42, height * 0.28, -rad * 0.20, rad * 0.68, height * 0.38),
        (0.0, height * 0.52, 0.0, rad * 0.55, height * 0.36),
    ]
    nu, nv = 16, 10
    for ox, oy, oz, rx, ry in lobes:
        verts, uvs, tris = [], [], []
        for iv in range(nv + 1):
            phi = math.pi * (iv / float(nv) - 0.5)
            cp, sp = math.cos(phi), math.sin(phi)
            for iu in range(nu + 1):
                th = 2.0 * math.pi * (iu / float(nu))
                verts.append([cx + ox + rx * cp * math.cos(th), base_y + oy + ry * sp, cz + oz + rx * cp * math.sin(th)])
                uvs.append([iu / float(nu), iv / float(nv)])
        st = nu + 1
        for iv in range(nv):
            for iu in range(nu):
                a = iv * st + iu
                b = a + 1
                c = a + st
                d = c + 1
                tris.extend([a, b, c, b, d, c])
        P = np.asarray(verts, dtype=np.float32)
        U = np.asarray(uvs, dtype=np.float32)
        I = np.asarray(tris, dtype=np.uint32)
        N = compute_smooth_normals(P, I)
        mb.add_chunk(P, N, U, I)


def _add_ground_disc(mb: MeshBuilder, radius: float = 9.0) -> None:
    n = 48
    verts = [[0.0, 0.0, 0.0]]
    uvs = [[0.5, 0.5]]
    tris = []
    for i in range(n + 1):
        a = 2.0 * math.pi * (i / float(n))
        verts.append([radius * math.cos(a), 0.0, radius * math.sin(a)])
        uvs.append([0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)])
    for i in range(1, n + 1):
        tris.extend([0, i + 1, i])
    P = np.asarray(verts, dtype=np.float32)
    N = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(P), 1))
    U = np.asarray(uvs, dtype=np.float32)
    I = np.asarray(tris, dtype=np.uint32)
    mb.add_chunk(P, N, U, I)


def build_micro_grove_glb(glb_path: Path) -> None:
    images_png: list[bytes] = []
    materials: list[dict] = []
    builders: list[MeshBuilder] = []

    # Material 0: Forest needle-duff floor
    materials.append({
        "name": "ForestFloorDuff",
        "pbrMetallicRoughness": {"baseColorFactor": [0.22, 0.17, 0.12, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.90},
    })
    mb_floor = MeshBuilder("MicroGrove_Floor", mat_idx=0)
    _add_ground_disc(mb_floor, radius=9.5)
    builders.append(mb_floor)

    for idx, (sp, x_pos, r_base, height, crown_rgb) in enumerate(SPECIES_SPECS):
        alb_b, nrm_b, mr_b = _load_or_synth_bark_pngs(sp)
        t_alb = len(images_png); images_png.append(alb_b)
        t_nrm = len(images_png); images_png.append(nrm_b)
        t_mr  = len(images_png); images_png.append(mr_b)

        bark_mat_idx = len(materials)
        materials.append({
            "name": f"Bark_{sp}",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": t_alb},
                "metallicRoughnessTexture": {"index": t_mr},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": t_nrm, "scale": 1.25},
            "occlusionTexture": {"index": t_mr, "strength": 0.85},
        })
        mb_trunk = MeshBuilder(f"Trunk_{sp}", mat_idx=bark_mat_idx)
        _add_tapered_trunk(mb_trunk, x_pos, 0.0, r_base, height * 0.62, seed=100 + idx)
        builders.append(mb_trunk)

        crown_mat_idx = len(materials)
        materials.append({
            "name": f"Crown_{sp}",
            "pbrMetallicRoughness": {
                "baseColorFactor": [crown_rgb[0], crown_rgb[1], crown_rgb[2], 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.78,
            },
        })
        mb_crown = MeshBuilder(f"Crown_{sp}", mat_idx=crown_mat_idx)
        _add_crown_cluster(mb_crown, x_pos, height * 0.56, 0.0, r_base * 3.1, height * 0.50)
        builders.append(mb_crown)

    write_glb(builders, [], [], materials, images_png, glb_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="CYBRVYBE Forest Example 01: 4-Species Micro-Grove GLB + RT")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--interactive", action="store_true", help="Open live interactive Vulkan 1.3 RT window")
    ap.add_argument("--show", action="store_true", help="Open rendered PNG after headless render")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    glb_path = args.out_dir / "micro_grove_4species.glb"
    build_micro_grove_glb(glb_path)
    assert glb_path.is_file() and glb_path.stat().st_size > 65536

    exe = _find_forest_exe()
    if args.interactive:
        cmd = [
            str(exe), "--gltf", str(glb_path),
            "--cam-pos", "0,2.4,9.2", "--cam-target", "0,2.5,0",
        ]
        print(f"[LAUNCH] Interactive Micro-Grove RT: {' '.join(cmd)}")
        return subprocess.call(cmd, cwd=str(exe.parent))

    out_png = args.out_dir / "01_micro_grove_4species.png"
    cmd = [
        str(exe), "--headless", "--gltf", str(glb_path),
        "--cam-pos", "0,2.4,9.2", "--cam-target", "0,2.5,0",
        "--width", "960", "--height", "540", "--samples", "16",
        "--render-frame", str(out_png),
    ]
    proc = subprocess.run(cmd, cwd=str(exe.parent))
    assert proc.returncode == 0 and out_png.is_file() and out_png.stat().st_size > 8192
    print(f"[PASS] 01_micro_grove_4species ({time.perf_counter()-t0:.2f}s) -> {out_png}")
    if args.show and sys.platform == "win32":
        os.startfile(str(out_png))  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
