"""Example 01 — 4-Species Sierra Micro-Grove GLB Assembler + Live/Headless RT Render.

Uses the reusable `simulature.flora.build_species_tree()` biomechanical tree generator,
`build_botanical_bough_prototypes()`, `make_botanical_foliage_atlases()`, and native 2K
`simulature` barks (`ponderosa_pine`, `incense_cedar`, `black_oak`, `white_alder`) to
assemble a hardware-instanced glTF 2.0 micro-grove with real branching & alpha-tested
botanical foliage, then renders it with `cybrvybe_forest.exe --gltf`.
"""
from __future__ import annotations

import argparse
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
from mesh_builder import MeshBuilder, compute_smooth_normals, png_bytes_from_img, sim_to_yup  # noqa: E402
from simulature.flora import (  # noqa: E402
    build_botanical_bough_prototypes,
    build_species_tree,
    make_botanical_foliage_atlases,
)

SPECIES_SPECS = [
    # (species, atlas_key, x_pos, height_m, dbh_m, seed)
    ("ponderosa_pine", "pine",  -5.4, 9.2, 0.54, 101),
    ("incense_cedar",  "cedar", -1.8, 8.6, 0.50, 202),
    ("black_oak",      "oak",    1.9, 7.6, 0.46, 303),
    ("white_alder",    "alder",  5.3, 8.0, 0.34, 404),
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


def _add_ground_disc(mb: MeshBuilder, radius: float = 13.5) -> None:
    n = 64
    verts = [[0.0, 0.0, 0.0]]
    uvs = [[0.5, 0.5]]
    tris = []
    for i in range(n + 1):
        a = 2.0 * np.pi * (i / float(n))
        verts.append([radius * np.cos(a), 0.0, radius * np.sin(a)])
        uvs.append([0.5 + 0.5 * np.cos(a), 0.5 + 0.5 * np.sin(a)])
    for i in range(1, n + 1):
        tris.extend([0, i + 1, i])
    P = np.asarray(verts, dtype=np.float32)
    N = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(P), 1))
    U = np.asarray(uvs, dtype=np.float32)
    I = np.asarray(tris, dtype=np.uint32)
    mb.add_chunk(P, N, U, I)


def build_micro_grove_glb(glb_path: Path, cache_dir: Path) -> tuple[int, int]:
    images_png: list[bytes] = []
    materials: list[dict] = []
    builders: list[MeshBuilder] = []

    # Material 0: Sierra forest floor needle duff
    materials.append({
        "name": "ForestFloorDuff",
        "pbrMetallicRoughness": {"baseColorFactor": [0.18, 0.14, 0.095, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.92},
    })
    mb_floor = MeshBuilder("MicroGrove_Floor", mat_idx=0)
    _add_ground_disc(mb_floor, radius=13.5)
    builders.append(mb_floor)

    # Generate or load cached botanical RGBA+Normal atlases (cedar, oak, alder)
    atlases = make_botanical_foliage_atlases(cache_dir=cache_dir)

    # Materials 1..4: real botanical foliage materials (3D Ponderosa needles + alpha-tested Cedar/Oak/Alder)
    mat_pine_fol = len(materials)
    materials.append({
        "name": "PonderosaNeedles",
        "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.52},
        "doubleSided": True,
    })

    fol_mat_map: dict[str, int] = {"ponderosa_pine": mat_pine_fol}
    for sp, key, cutoff in (
        ("incense_cedar", "cedar", 0.36),
        ("black_oak", "oak", 0.42),
        ("white_alder", "alder", 0.42),
    ):
        alb_b, nrm_b = atlases[key]
        i_alb = len(images_png); images_png.append(alb_b)
        i_nrm = len(images_png); images_png.append(nrm_b)
        fol_mat_map[sp] = len(materials)
        materials.append({
            "name": f"Foliage_{sp}",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": i_alb},
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.52,
            },
            "normalTexture": {"index": i_nrm, "scale": 1.10},
            "alphaMode": "MASK",
            "alphaCutoff": cutoff,
            "doubleSided": True,
        })

    # Build reusable hardware-instanced botanical bough prototypes via simulature.flora
    proto_pine  = [MeshBuilder(f"Proto_Pine_{k}",  mat_pine_fol) for k in range(6)]
    proto_cedar = [MeshBuilder(f"Proto_Cedar_{k}", fol_mat_map["incense_cedar"]) for k in range(3)]
    proto_oak   = [MeshBuilder(f"Proto_Oak_{k}",   fol_mat_map["black_oak"]) for k in range(3)]
    proto_alder = [MeshBuilder(f"Proto_Alder_{k}", fol_mat_map["white_alder"]) for k in range(3)]
    build_botanical_bough_prototypes(
        proto_pine, proto_cedar, proto_oak, proto_alder,
        sim_to_yup, compute_smooth_normals, crown_density=1.25,
    )
    proto_builders = proto_pine + proto_cedar + proto_oak + proto_alder
    proto_offsets = {"ponderosa_pine": 0, "incense_cedar": 6, "black_oak": 9, "white_alder": 12}

    instanced_nodes: list[tuple[int, list[float], list[float], float]] = []
    total_wood_tris = 0

    for sp, _, x_pos, height_m, dbh_m, seed in SPECIES_SPECS:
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
            "normalTexture": {"index": t_nrm, "scale": 1.30},
            "occlusionTexture": {"index": t_mr, "strength": 0.85},
        })

        tree = build_species_tree(
            sp, height_m=height_m, dbh_m=dbh_m, seed=seed,
            crown_density=1.25, origin_yup=(x_pos, 0.0, 0.0),
        )
        mb_wood = MeshBuilder(f"TreeWood_{sp}", mat_idx=bark_mat_idx)
        mb_wood.add_chunk(tree.wood_pos, tree.wood_nrm, tree.wood_uv, tree.wood_idx, tree.wood_col)
        builders.append(mb_wood)
        total_wood_tris += len(tree.wood_idx) // 3

        p_off = proto_offsets[sp]
        for local_pi, trans, quat, scl in tree.boughs:
            instanced_nodes.append((p_off + local_pi, trans, quat, scl))

    write_glb(builders, proto_builders, instanced_nodes, materials, images_png, glb_path)
    return total_wood_tris, len(instanced_nodes)


def main() -> int:
    ap = argparse.ArgumentParser(description="CYBRVYBE Forest Example 01: 4-Species Botanical Micro-Grove GLB + RT")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--interactive", action="store_true", help="Open live interactive Vulkan 1.3 RT window")
    ap.add_argument("--show", action="store_true", help="Open rendered PNG after headless render")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    glb_path = args.out_dir / "micro_grove_4species.glb"
    # Remove any stale cooked .aether pack so cybrvybe_forest always reflects fresh GLB geometry
    for stale in args.out_dir.glob("micro_grove_4species.glb*.aether*"):
        stale.unlink()

    wood_tris, n_boughs = build_micro_grove_glb(glb_path, args.out_dir / "_flora_cache")
    assert glb_path.is_file() and glb_path.stat().st_size > 65536 and n_boughs > 150

    exe = _find_forest_exe()
    if args.interactive:
        cmd = [
            str(exe), "--gltf", str(glb_path),
            "--cam-pos", "0,3.8,14.8", "--cam-target", "0,4.2,0",
        ]
        print(f"[LAUNCH] Interactive Micro-Grove RT: {' '.join(cmd)}")
        return subprocess.call(cmd, cwd=str(exe.parent))

    out_png = args.out_dir / "01_micro_grove_4species.png"
    cmd = [
        str(exe), "--headless", "--gltf", str(glb_path),
        "--cam-pos", "0,3.8,14.8", "--cam-target", "0,4.2,0",
        "--width", "960", "--height", "540", "--samples", "16",
        "--render-frame", str(out_png),
    ]
    proc = subprocess.run(cmd, cwd=str(exe.parent))
    assert proc.returncode == 0 and out_png.is_file() and out_png.stat().st_size > 8192
    print(
        f"[PASS] 01_micro_grove_4species | wood_tris={wood_tris:,} bough_instances={n_boughs} "
        f"({time.perf_counter()-t0:.2f}s) -> {out_png}"
    )
    if args.show and sys.platform == "win32":
        os.startfile(str(out_png))  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
