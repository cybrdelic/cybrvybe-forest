# CYBRVYBE Forest — Yosemite Valley World Repository

Thin world repository for the **Simulature Yosemite Valley Forest** real-time path-traced biome, plugging into world-free **`cybrvybe-engine`** via `IWorldModule` + `WorldProfile`, **`cybr-motion`** for active-ragdoll locomotion, and **`simulature`** (`v0.3.0+`) for multi-physics bark, foliage, terrain, climate, and ecology synthesis.

## Architecture
- `builder/` — Modular 6-file Python scene assembler calling `simulature.matter`, `simulature.flora`, `simulature.terrain`, and `simulature.ecology` to produce hardware-instanced glTF 2.0 (`yosemite_forest.glb`) + sidecars (zero Isla Vista or hardcoded user-path dependencies).
- `assets.manifest.json` + `scripts/sync_assets.py` — Zero-copy directory junction sync from **`D:\cybr-assets`** (`CYBR_ASSETS_DIR` override; Google Drive backup friendly) into local gitignored `assets/`.
- `src/yosemite_forest/` + `src/main.cpp` + `CMakeLists.txt` — Thin `YosemiteForestWorldModule : IWorldModule` C++ module (wildlife, seasons, Mycelium X-Ray HUD, creek spatial audio) linking standalone world-agnostic `aether_core` (`deps/cybrvybe-engine`) and `cybr-motion`.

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

## Standalone World Examples (`examples/`)

| # | Script | What It Demonstrates | Output / Mode |
|---:|---|---|---|
| 01 | `examples/01_micro_grove_4species.py` | Assemble a 4-species micro-grove `.glb` using native 2K `simulature` barks + `builder/glb_writer.py` | Headless RT PNG / `--interactive` live RT |
| 02 | `examples/02_ecology_and_mycelium_map.py` | Parse `terrain_height.bin` (`SV18`), `forest_metadata.bin` (`SFM1`) & `mycelium_highways.bin` (`SMH1`) | 2-panel canopy & Wood-Wide Web map PNG |
| 03 | `examples/03_forest_camera_tour.py` | `sync_assets.py --check`, `cybrvybe_forest.exe --self-test` & dual-camera Yosemite RT tour | Dual-camera sheet PNG / `--interactive` live RT |

```powershell
# Run all 3 forest examples headlessly (outputs written to gitignored examples/out/)
python examples/run_all.py

# Optional (Windows): install branded Desktop shortcuts under Desktop\CYBR Examples\04 Cybrvybe-Forest\
pwsh -File examples/install_desktop_shortcuts.ps1
```
