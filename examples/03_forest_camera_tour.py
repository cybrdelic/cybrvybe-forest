"""Example 03 — Yosemite Forest Asset Check, Engine Self-Test & Dual-Camera RT Tour.

Verifies zero-copy asset junctions (`scripts/sync_assets.py --check`), runs
`cybrvybe_forest.exe --self-test`, and captures 2 Yosemite Valley camera presets
headlessly into a side-by-side contact sheet (or launches the full live interactive
forest window when `--interactive` is passed).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent / "out"


def _find_forest_exe() -> Path:
    for cand in (
        REPO_ROOT / "build-release" / "cybrvybe_forest.exe",
        REPO_ROOT / "build" / "Release" / "cybrvybe_forest.exe",
        REPO_ROOT / "build" / "cybrvybe_forest.exe",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("cybrvybe_forest.exe not found under build-release/ or build/")


def main() -> int:
    ap = argparse.ArgumentParser(description="CYBRVYBE Forest Example 03: Forest Camera Tour")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--interactive", action="store_true", help="Launch live interactive Yosemite Forest RT Studio")
    ap.add_argument("--show", action="store_true", help="Open generated contact sheet PNG")
    args = ap.parse_args()

    t0 = time.perf_counter()
    # 1. Verify asset junctions
    chk = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "sync_assets.py"), "--check"], cwd=str(REPO_ROOT))
    assert chk.returncode == 0, "sync_assets.py --check failed"

    exe = _find_forest_exe()
    if args.interactive:
        print(f"[LAUNCH] Interactive Yosemite Forest: {exe}")
        return subprocess.call([str(exe), "--realtime"], cwd=str(exe.parent))

    # 2. Verify engine self-test
    st = subprocess.run([str(exe), "--self-test"], cwd=str(exe.parent))
    assert st.returncode == 0, "cybrvybe_forest.exe --self-test failed"

    # 3. Capture 2 headless camera stops of Yosemite Valley Forest
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stops = [
        (0, "Preset 0 - Valley Floor & Pine Canopy", args.out_dir / "_tour_cam0.png"),
        (1, "Preset 1 - Alpine Creek & Cedar Crossing", args.out_dir / "_tour_cam1.png"),
    ]
    imgs = []
    for preset_idx, label, png_path in stops:
        if png_path.is_file():
            png_path.unlink()
        cmd = [
            str(exe), "--headless", "--scene", "simulature-forest",
            "--cam-preset", str(preset_idx),
            "--width", "960", "--height", "540", "--samples", "12",
            "--render-frame", str(png_path),
        ]
        p = subprocess.run(cmd, cwd=str(exe.parent))
        assert p.returncode == 0 and png_path.is_file() and png_path.stat().st_size > 8192
        imgs.append((label, Image.open(png_path).convert("RGB")))

    # Stitch side-by-side contact sheet
    tw, th, pad, hdr, lbl = 720, 405, 12, 36, 26
    canvas = Image.new("RGB", (pad * 3 + tw * 2, hdr + lbl + th + pad * 2), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), "CYBRVYBE Forest 03 - Yosemite Valley Dual-Camera RT Tour (1-SPP Vulkan Path Tracer)", fill=(235, 240, 246))
    for i, (label, im) in enumerate(imgs):
        ox = pad + i * (tw + pad)
        oy = hdr + pad
        draw.rectangle([ox, oy, ox + tw, oy + lbl - 2], fill=(30, 34, 42))
        draw.text((ox + 8, oy + 5), label, fill=(224, 232, 240))
        canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (ox, oy + lbl))

    out_png = args.out_dir / "03_forest_camera_tour.png"
    canvas.save(out_png)
    print(f"[PASS] 03_forest_camera_tour | self-test + 2 RT stops ({time.perf_counter()-t0:.2f}s) -> {out_png}")
    if args.show and sys.platform == "win32":
        os.startfile(str(out_png))  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
