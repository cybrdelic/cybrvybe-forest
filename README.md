# CYBRVYBE Forest — Yosemite Valley World Repository

Thin world repository for the **Simulature Yosemite Valley Forest** real-time path-traced biome, plugging into world-free **`cybrvybe-engine`** via `IWorldModule` + `WorldProfile`, **`cybr-motion`** for active-ragdoll locomotion, and **`simulature`** (`v0.3.0+`) for multi-physics bark, foliage, terrain, climate, and ecology synthesis.

## Architecture
- `builder/` — Modular 6-file Python scene assembler calling `simulature.matter`, `simulature.flora`, `simulature.terrain`, and `simulature.ecology` to produce hardware-instanced glTF 2.0 (`yosemite_forest.glb`) + sidecars (zero Isla Vista or hardcoded user-path dependencies).
- `assets.manifest.json` + `scripts/sync_assets.py` — Zero-copy directory junction sync from **`D:\cybr-assets`** (`CYBR_ASSETS_DIR` override; Google Drive backup friendly) into local gitignored `assets/`.
- `src/yosemite_forest/` + `src/main.cpp` + `CMakeLists.txt` — Thin `YosemiteForestWorldModule : IWorldModule` C++ module (wildlife, seasons, Mycelium X-Ray HUD, creek spatial audio) linking world-free `aether_core` (`AETHER_WITH_ISLA_VISTA=OFF`) and standalone `cybr-motion`.

## Quick Start

```powershell
# 1. Link shared + Yosemite world assets from D:\cybr-assets (zero-copy junctions!)
python scripts/sync_assets.py
python scripts/sync_assets.py --check

# 2. Build standalone cybrvybe_forest.exe (world-free cybrvybe-engine + cybr-motion)
cmake -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCYBRVYBE_ENGINE_DIR=../cybrvybe-engine `
  -DCYBR_MOTION_DIR=../cybr-motion
cmake --build build-release --target cybrvybe_forest
.\build-release\cybrvybe_forest.exe --self-test
.\build-release\cybrvybe_forest.exe --realtime

# 3. Rebuild Yosemite Forest GLB straight into D:\cybr-assets\worlds\yosemite-forest\
python builder/build_yosemite_scene.py
```
