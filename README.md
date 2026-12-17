# CYBRVYBE Forest — Yosemite Valley World Repository

Thin world repository for the **Simulature Yosemite Valley Forest** real-time path-traced biome, designed to plug into **`cybrvybe-engine`** via `IWorldModule` + `WorldProfile` and consume biological/material physics outputs from **`simulature`** (`v0.2.0+`).

## Architecture
- `builder/` — Modular 6-file Python scene assembler calling `simulature.matter`, `simulature.flora`, `simulature.terrain`, and `simulature.ecology` to produce hardware-instanced glTF 2.0 (`yosemite_forest.glb`) + sidecars (zero Isla Vista or engine path dependencies).
- `assets.manifest.json` + `scripts/sync_assets.py` — Zero-copy directory junction sync from **`D:\cybr-assets`** (`CYBR_ASSETS_DIR` override; Google Drive backup friendly) into local gitignored `assets/`.
- `deps/cybrvybe-engine/` *(Phase C)* — Pinned Git submodule pointing to `cybrvybe-engine`.
- `src/yosemite_forest/` *(Phase C)* — Thin `YosemiteForestWorldModule : IWorldModule` C++ module (wildlife, seasons, Mycelium X-Ray HUD, creek spatial audio).

## Quick Start

```powershell
# 1. Link shared + Yosemite world assets from D:\cybr-assets (zero-copy junctions!)
python scripts/sync_assets.py

# 2. Rebuild Yosemite Forest GLB straight into D:\cybr-assets\worlds\yosemite-forest\
python builder/build_yosemite_scene.py
```
