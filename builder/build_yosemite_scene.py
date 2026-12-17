"""Yosemite Valley Forest Scene Assembler (Decoupled from Simulature & Engine Paths).

Composes pure-physics biological assets from `simulature` (`matter`, `flora`, `terrain`,
`ecology`) into a hardware-instanced, spatial-tiled glTF 2.0 `.glb` scene pack.

Usage:
    python build_yosemite_scene.py --out-glb path/to/yosemite_forest.glb
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SCENE_DIR = Path(__file__).resolve().parent
if str(SCENE_DIR) not in sys.path:
    sys.path.insert(0, str(SCENE_DIR))

from simulature.flora import make_botanical_foliage_atlases
from simulature.terrain import UnifiedRootUpliftTerrain

from forest_ecology import (
    build_3species_canopies,
    build_animated_wildlife_and_pulses,
    build_ecological_forest_floor,
    sweep_3species_trees_and_roots,
)
from glb_writer import write_glb
from mesh_builder import EcoFieldSampler, MeshBuilder, SpatialMeshGrid
from terrain_water_camp import build_terrain_stream_bridge_and_peaks
from textures import (
    build_sierra_climate_fields,
    ensure_simulature_bark_suite,
    ensure_simulature_surfaces,
    make_bark_textures,
    make_deadwood_texture,
    make_forest_floor_textures,
    make_granite_textures,
    make_timber_textures,
)


def build_scene(
    *,
    eco_npz: Path,
    bark_suite_dir: Path,
    foliage_cache: Path,
    surface_cache: Path,
    simulature_out: Path,
    out_glb: Path,
) -> Path:
    t0 = time.perf_counter()
    data = np.load(eco_npz)
    print(
        f"[Yosemite Forest Scene v26] Loaded {int(data['n_total_trees'][0])} 4-species trees, "
        f"{len(data['myc_p0']):,} 3D mycelium cords, {len(data['mushrooms'])} mushrooms from {eco_npz.name}"
    )

    terrain = UnifiedRootUpliftTerrain(data["root_mounds"])
    eco = EcoFieldSampler(data)

    ensure_simulature_surfaces(surface_cache, simulature_out)
    ensure_simulature_bark_suite(bark_suite_dir, res=2048)
    sierra_climate = build_sierra_climate_fields(size=256)

    barks = make_bark_textures(bark_suite_dir)
    bark_alb, bark_nrm, bark_mr = barks["ponderosa"]
    cedar_alb, cedar_nrm, cedar_mr = barks["cedar"]
    oak_alb, oak_nrm, oak_mr = barks["oak"]
    alder_alb, alder_nrm, alder_mr = barks["alder"]
    bark_hgt = barks["ponderosa_disp"]

    fl_alb, fl_nrm = make_forest_floor_textures(surface_cache, sierra_climate)
    gran_alb, gran_nrm = make_granite_textures(surface_cache, sierra_climate)
    dead_alb = make_deadwood_texture(bark_suite_dir, sierra_climate)
    wood_alb, wood_nrm, wood_mr = make_timber_textures(surface_cache, bark_suite_dir)
    fol_atlases = make_botanical_foliage_atlases(cache_dir=foliage_cache)
    cedar_f_alb, cedar_f_nrm = fol_atlases["cedar"]
    oak_f_alb, oak_f_nrm = fol_atlases["oak"]
    alder_f_alb, alder_f_nrm = fol_atlases["alder"]

    images_png = [
        bark_alb, bark_nrm, bark_mr,         # 0, 1, 2
        fl_alb, fl_nrm,                      # 3, 4
        gran_alb, gran_nrm,                  # 5, 6
        dead_alb,                            # 7
        wood_alb, wood_nrm, wood_mr,         # 8, 9, 10
        cedar_alb, cedar_nrm,                # 11, 12
        oak_alb, oak_nrm,                    # 13, 14
        cedar_f_alb, cedar_f_nrm,            # 15, 16
        oak_f_alb, oak_f_nrm,                # 17, 18
        alder_f_alb, alder_f_nrm,            # 19, 20
        cedar_mr, oak_mr,                    # 21, 22
        alder_alb, alder_nrm, alder_mr,      # 23, 24, 25
    ]

    materials = [
        {"name": "PonderosaJigsawBark", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 2}, "metallicFactor": 0.0, "roughnessFactor": 1.0}, "normalTexture": {"index": 1, "scale": 1.35}},
        {"name": "PonderosaLimbBark", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "baseColorFactor": [0.76, 0.70, 0.64, 1.0], "metallicRoughnessTexture": {"index": 2}, "metallicFactor": 0.0, "roughnessFactor": 1.0}, "normalTexture": {"index": 1, "scale": 1.20}},
        {"name": "SierraDeadwood", "pbrMetallicRoughness": {"baseColorTexture": {"index": 7}, "metallicRoughnessTexture": {"index": 2}, "metallicFactor": 0.0, "roughnessFactor": 1.0}, "normalTexture": {"index": 1, "scale": 1.25}},
        {"name": "PonderosaNeedles", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.52}, "doubleSided": True},
        {"name": "IncenseCedarBark", "pbrMetallicRoughness": {"baseColorTexture": {"index": 11}, "metallicRoughnessTexture": {"index": 21}, "metallicFactor": 0.0, "roughnessFactor": 1.0}, "normalTexture": {"index": 12, "scale": 1.35}},
        {"name": "YosemiteForestFloor", "pbrMetallicRoughness": {"baseColorTexture": {"index": 3}, "metallicFactor": 0.0, "roughnessFactor": 0.94}, "normalTexture": {"index": 4, "scale": 1.25}},
        {"name": "SierraGranite", "pbrMetallicRoughness": {"baseColorTexture": {"index": 5}, "metallicFactor": 0.0, "roughnessFactor": 0.88}, "normalTexture": {"index": 6, "scale": 1.40}},
        {"name": "SierraMeadowGrass", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.68}, "doubleSided": True},
        {"name": "YosemiteBrackenFern", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.60}, "doubleSided": True},
        {"name": "YosemiteAlpineCreek", "pbrMetallicRoughness": {"baseColorFactor": [0.96, 0.99, 1.00, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.012}},
        {"name": "SierraManzanita", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.64}, "doubleSided": True},
        {"name": "FallenPineDuff", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.90}, "doubleSided": True},
        {"name": "YosemiteCedarTimber", "pbrMetallicRoughness": {"baseColorTexture": {"index": 8}, "metallicRoughnessTexture": {"index": 10}, "metallicFactor": 0.0, "roughnessFactor": 1.0}, "normalTexture": {"index": 9, "scale": 1.15}},
        {"name": "BlackOakBark", "pbrMetallicRoughness": {"baseColorTexture": {"index": 13}, "metallicRoughnessTexture": {"index": 22}, "metallicFactor": 0.0, "roughnessFactor": 1.0}, "normalTexture": {"index": 14, "scale": 1.35}},
        {"name": "IncenseCedarFoliage", "pbrMetallicRoughness": {"baseColorTexture": {"index": 15}, "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.52}, "normalTexture": {"index": 16, "scale": 1.10}, "alphaMode": "MASK", "alphaCutoff": 0.36, "doubleSided": True},
        {"name": "BlackOakFoliage", "pbrMetallicRoughness": {"baseColorTexture": {"index": 17}, "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.52}, "normalTexture": {"index": 18, "scale": 1.10}, "alphaMode": "MASK", "alphaCutoff": 0.42, "doubleSided": True},
        {"name": "RiparianSedge", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.58}, "doubleSided": True},
        {"name": "ForestMossCushion", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.92}, "doubleSided": True},
        {"name": "SierraWildflowers", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.50}, "doubleSided": True},
        {"name": "EmergentMushrooms", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.62}, "doubleSided": True},
        {"name": "ReservedSlot20", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.90}},
        {"name": "UndergroundRoots", "pbrMetallicRoughness": {"baseColorFactor": [0.58, 0.38, 0.22, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.85}},
        {"name": "MyceliumEcto", "pbrMetallicRoughness": {"baseColorFactor": [0.16, 0.90, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.25}, "emissiveFactor": [0.16, 0.90, 1.0]},
        {"name": "MyceliumSapro", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.58, 0.10, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.25}, "emissiveFactor": [1.0, 0.58, 0.10]},
        {"name": "RiparianAlderFoliage", "pbrMetallicRoughness": {"baseColorTexture": {"index": 19}, "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.52}, "normalTexture": {"index": 20, "scale": 1.10}, "alphaMode": "MASK", "alphaCutoff": 0.42, "doubleSided": True},
        {"name": "CampCanvasTent", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.92}, "doubleSided": True},
        {"name": "CampBrassLantern", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.72, 0.28, 1.0], "metallicFactor": 0.15, "roughnessFactor": 0.22}, "emissiveFactor": [1.0, 0.66, 0.20]},
        {"name": "SubsurfaceBedrock", "pbrMetallicRoughness": {"baseColorTexture": {"index": 5}, "metallicFactor": 0.0, "roughnessFactor": 0.94}, "normalTexture": {"index": 6, "scale": 1.25}},
        {"name": "SubsurfaceWaterTable", "pbrMetallicRoughness": {"baseColorFactor": [0.10, 0.52, 0.88, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.12}, "emissiveFactor": [0.06, 0.36, 0.80]},
        {"name": "SierraWildlife", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.05, "roughnessFactor": 0.52}, "doubleSided": True},
        {"name": "PonderosaPineCones", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.86}},
        {"name": "WhiteAlderBark", "pbrMetallicRoughness": {"baseColorTexture": {"index": 23}, "metallicRoughnessTexture": {"index": 25}, "metallicFactor": 0.0, "roughnessFactor": 1.0}, "normalTexture": {"index": 24, "scale": 1.25}},
    ]

    mb_floor = MeshBuilder("SierraValleyFloor", 5)
    mb_water = MeshBuilder("YosemiteAlpineCreek", 9)
    mb_peaks = MeshBuilder("SierraGranitePeaks", 6)
    mb_bridge_deck = MeshBuilder("YosemiteTimberBridgeDeck", 12)
    mb_bridge_logs = MeshBuilder("YosemiteTimberBridgeLogs", 0)
    mb_log = MeshBuilder("FallenNurseLogs", 2)
    mb_tent = MeshBuilder("CampCanvasTent", 25)
    mb_lantern = MeshBuilder("CampBrassLantern", 26)
    mb_bedrock = MeshBuilder("SubsurfaceBedrock", 27)
    mb_watertable = MeshBuilder("SubsurfaceWaterTable", 28)
    mb_sub_roots = MeshBuilder("UndergroundRoots", 21)
    mb_myc_ecto = MeshBuilder("MyceliumEcto", 22)
    mb_myc_sapro = MeshBuilder("MyceliumSapro", 23)

    grid_pine_trunk = SpatialMeshGrid("PonderosaTrunks", 0, cell_m=42.0)
    grid_pine_limb = SpatialMeshGrid("PonderosaLimbs", 1, cell_m=42.0)
    grid_cedar_trunk = SpatialMeshGrid("IncenseCedarTrunks", 4, cell_m=42.0)
    grid_oak_trunk = SpatialMeshGrid("BlackOakTrunks", 13, cell_m=42.0)
    grid_alder_trunk = SpatialMeshGrid("WhiteAlderTrunks", 31, cell_m=42.0)
    grid_dead = SpatialMeshGrid("SierraSnagsAndStubs", 2, cell_m=42.0)
    grid_surface_roots = SpatialMeshGrid("SurfaceRootButtresses", 0, cell_m=32.0)
    grid_rocks = SpatialMeshGrid("SierraBoulders", 6, cell_m=40.0)
    grid_cobbles = SpatialMeshGrid("MicroMid/RiverCobbles", 6, cell_m=24.0)
    grid_camp_micro = SpatialMeshGrid("Micro/CampGravel", 6, cell_m=10.0)
    grid_pinecones = SpatialMeshGrid("Micro/PineCones", 30, cell_m=12.0)

    grid_grass = SpatialMeshGrid("SierraMeadowGrass", 7, cell_m=26.0)
    grid_duff = SpatialMeshGrid("MicroMid/FallenPineDuff", 11, cell_m=26.0)
    grid_fern = SpatialMeshGrid("YosemiteBrackenFern", 8, cell_m=26.0)
    grid_shrub = SpatialMeshGrid("SierraManzanita", 10, cell_m=32.0)
    grid_riparian = SpatialMeshGrid("RiparianSedge", 16, cell_m=26.0)
    grid_moss = SpatialMeshGrid("MicroMid/ForestMoss", 17, cell_m=26.0)
    grid_wildflower = SpatialMeshGrid("SierraWildflowers", 18, cell_m=26.0)
    grid_mushroom = SpatialMeshGrid("MicroMid/EmergentMushrooms", 19, cell_m=26.0)
    grid_twig = SpatialMeshGrid("MicroMid/FallenTwigs", 2, cell_m=26.0)

    mb_pine_boughs = [MeshBuilder(f"PonderosaBoughProto_{i}", 3) for i in range(6)]
    mb_cedar_boughs = [MeshBuilder(f"IncenseCedarBoughProto_{i}", 14) for i in range(3)]
    mb_oak_boughs = [MeshBuilder(f"BlackOakBoughProto_{i}", 15) for i in range(3)]
    mb_alder_boughs = [MeshBuilder(f"RiparianAlderBoughProto_{i}", 24) for i in range(3)]
    mb_hawk = MeshBuilder("WildlifeHawk", 29)
    mb_dragonfly = MeshBuilder("WildlifeDragonfly", 29)
    mb_butterfly = MeshBuilder("WildlifeButterfly", 29)
    mb_pulse_ecto = MeshBuilder("MyceliumPulseEcto", 22)
    mb_pulse_sapro = MeshBuilder("MyceliumPulseSapro", 23)

    proto_builders = mb_pine_boughs + mb_cedar_boughs + mb_oak_boughs + mb_alder_boughs + [
        mb_hawk, mb_dragonfly, mb_butterfly, mb_pulse_ecto, mb_pulse_sapro
    ]

    build_terrain_stream_bridge_and_peaks(
        terrain, eco, mb_floor, mb_water, mb_peaks, mb_bridge_deck, mb_bridge_logs,
        grid_rocks, grid_cobbles, mb_log, mb_tent, mb_lantern, mb_bedrock, mb_watertable,
    )
    sweep_3species_trees_and_roots(
        data, terrain, eco, bark_hgt,
        grid_pine_trunk, grid_pine_limb, grid_cedar_trunk, grid_oak_trunk, grid_alder_trunk, grid_dead, grid_surface_roots,
        mb_sub_roots, mb_myc_ecto, mb_myc_sapro,
    )
    canopy_nodes = build_3species_canopies(data, mb_pine_boughs, mb_cedar_boughs, mb_oak_boughs, mb_alder_boughs)
    build_ecological_forest_floor(
        data, terrain, eco, grid_rocks, mb_log,
        grid_grass, grid_duff, grid_fern, grid_shrub, grid_riparian, grid_moss, grid_wildflower, grid_mushroom, grid_twig,
        grid_camp_micro, grid_pinecones,
    )
    actor_nodes = build_animated_wildlife_and_pulses(mb_hawk, mb_dragonfly, mb_butterfly, mb_pulse_ecto, mb_pulse_sapro, 15)

    builders = [
        mb_floor, mb_water, mb_peaks, mb_bridge_deck, mb_bridge_logs,
        mb_log, mb_tent, mb_lantern, mb_bedrock, mb_watertable,
        mb_sub_roots, mb_myc_ecto, mb_myc_sapro,
    ]
    for g in (
        grid_pine_trunk, grid_pine_limb, grid_cedar_trunk, grid_oak_trunk, grid_alder_trunk, grid_dead, grid_surface_roots,
        grid_rocks, grid_cobbles, grid_camp_micro, grid_pinecones,
        grid_grass, grid_duff, grid_fern, grid_shrub, grid_riparian, grid_moss, grid_wildflower, grid_mushroom, grid_twig,
    ):
        builders.extend(g.builders())

    write_glb(builders, proto_builders, canopy_nodes + actor_nodes, materials, images_png, out_glb)
    print(f"[Yosemite Forest Scene] Total export time: {time.perf_counter()-t0:.2f}s -> {out_glb}")
    return out_glb


def main() -> None:
    manifest = json.loads((SCENE_DIR / "manifest.json").read_text(encoding="utf-8"))
    default_sim_out = (SCENE_DIR / manifest["simulature_out"]).resolve()
    assets_root = Path(os.environ.get("CYBR_ASSETS_DIR", manifest.get("default_assets_root", "D:/cybr-assets")))
    default_glb = (
        assets_root / manifest["default_out_glb_rel"]
        if assets_root.is_dir()
        else (SCENE_DIR.parent / "out" / "yosemite_forest.glb")
    )

    p = argparse.ArgumentParser(description="Build decoupled Yosemite Valley Forest GLB from Simulature physics assets")
    p.add_argument("--simulature-out", type=Path, default=default_sim_out)
    p.add_argument("--eco-npz", type=Path, default=None)
    p.add_argument("--bark-suite-dir", type=Path, default=None)
    p.add_argument("--foliage-cache", type=Path, default=None)
    p.add_argument("--surface-cache", type=Path, default=None)
    p.add_argument("--out-glb", type=Path, default=default_glb)
    args = p.parse_args()

    sim_out = args.simulature_out.resolve()
    default_bark_suite = (
        assets_root / manifest["bark_suite_rel"]
        if assets_root.is_dir()
        else (sim_out / "bark_v26")
    )
    build_scene(
        eco_npz=args.eco_npz or (sim_out / manifest["eco_npz_rel"]),
        bark_suite_dir=args.bark_suite_dir or default_bark_suite,
        foliage_cache=args.foliage_cache or (sim_out / manifest["foliage_cache_rel"]),
        surface_cache=args.surface_cache or (sim_out / manifest["surface_cache_rel"]),
        simulature_out=sim_out,
        out_glb=args.out_glb.resolve(),
    )


if __name__ == "__main__":
    main()
