"""Example 02 — Yosemite Ecology, Watershed Terrain & 3D Mycelium Highway Map.

Parses the cooked Simulature Yosemite Forest binary sidecars (`terrain_height.bin` SV18,
`forest_metadata.bin` SFM1, `mycelium_highways.bin` SMH1), prints the species & Wood-Wide
Web census, and exports a crisp 2-panel top-down cartographic map PNG.
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets" / "simulature_forest"
OUT_DIR = Path(__file__).resolve().parent / "out"

SPECIES_NAMES = {0: "Ponderosa Pine", 1: "Incense Cedar", 2: "Black Oak", 3: "White Alder"}
SPECIES_RGB = {
    0: (48, 168, 72),    # Pine: deep Sierra green
    1: (196, 114, 46),   # Cedar: cinnamon-amber
    2: (224, 198, 62),   # Oak: golden-chartreuse
    3: (92, 212, 168),   # Alder: riparian mint
}


def load_sv18_heightfield(path: Path):
    raw = path.read_bytes()
    magic, nx, ny, x0, x1, y0, y1 = struct.unpack_from("<4sIIffff", raw, 0)
    assert magic == b"SV18", f"Expected SV18 magic, got {magic!r}"
    z = np.frombuffer(raw, dtype=np.float32, offset=28).reshape(ny, nx)
    return z, (x0, x1, y0, y1)


def load_sfm1_trees(path: Path):
    raw = path.read_bytes()
    magic, count = struct.unpack_from("<4sI", raw, 0)
    assert magic == b"SFM1", f"Expected SFM1 magic, got {magic!r}"
    trees = []
    off = 8
    for _ in range(count):
        rec = struct.unpack_from("<10fII", raw, off)
        off += 48
        trees.append(rec)
    return trees


def load_smh1_mycelium(path: Path):
    raw = path.read_bytes()
    magic, count = struct.unpack_from("<4sI", raw, 0)
    assert magic == b"SMH1", f"Expected SMH1 magic, got {magic!r}"
    highways = []
    off = 8
    for _ in range(count):
        rec = struct.unpack_from("<7fI", raw, off)
        off += 32
        highways.append(rec)
    return highways


def main() -> int:
    ap = argparse.ArgumentParser(description="CYBRVYBE Forest Example 02: Ecology & Mycelium Map")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--show", action="store_true", help="Open generated map PNG")
    args = ap.parse_args()

    t0 = time.perf_counter()
    z, (x0, x1, y0, y1) = load_sv18_heightfield(ASSETS_DIR / "terrain_height.bin")
    trees = load_sfm1_trees(ASSETS_DIR / "forest_metadata.bin")
    highways = load_smh1_mycelium(ASSETS_DIR / "mycelium_highways.bin")

    assert len(trees) > 100 and len(highways) > 10
    counts = {0: 0, 1: 0, 2: 0, 3: 0, "snag": 0}
    for rec in trees:
        flags = rec[10]
        if flags & 0x100:
            counts["snag"] += 1
        counts[flags & 0xFF] = counts.get(flags & 0xFF, 0) + 1
    n_ecto = sum(1 for h in highways if h[7] == 0)
    n_sapro = sum(1 for h in highways if h[7] == 1)

    # Render NW-lit hillshade + elevation tint at 540x540 per panel
    Z = z[::-1]
    ny, nx = Z.shape
    dz_dy, dz_dx = np.gradient(Z, (y1 - y0) / max(ny - 1, 1), (x1 - x0) / max(nx - 1, 1))
    inv_n = 1.0 / np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)
    shade = np.clip((-dz_dx * -0.55 - dz_dy * 0.45 + 0.70) * inv_n, 0.12, 1.0)
    zn = np.clip((Z - Z.min()) / max(float(Z.max() - Z.min()), 1e-4), 0.0, 1.0)
    base_rgb = np.stack([
        (0.16 + 0.30 * zn) * shade,
        (0.22 + 0.28 * zn) * shade,
        (0.18 + 0.24 * zn) * shade,
    ], axis=-1)
    base_u8 = (np.clip(base_rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)

    pw, ph = 540, 540
    im_trees = Image.fromarray(base_u8, mode="RGB").resize((pw, ph), Image.Resampling.BILINEAR)
    im_myc = Image.fromarray((base_u8 * 0.55).astype(np.uint8), mode="RGB").resize((pw, ph), Image.Resampling.BILINEAR)

    def to_px(wx: float, z_world: float) -> tuple[float, float]:
        y_sim = -z_world
        px = (wx - x0) / (x1 - x0) * (pw - 1)
        py = (1.0 - (y_sim - y0) / (y1 - y0)) * (ph - 1)
        return px, py

    d_t = ImageDraw.Draw(im_trees)
    for rec in trees:
        wx, _, zw, _, dbh, _, _, _, _, _, flags, _ = rec
        px, py = to_px(wx, zw)
        if 0 <= px < pw and 0 <= py < ph:
            r = max(1.8, min(6.0, dbh * 4.5))
            col = (155, 148, 140) if (flags & 0x100) else SPECIES_RGB.get(flags & 0xFF, (220, 220, 220))
            d_t.ellipse([px - r, py - r, px + r, py + r], fill=col, outline=(20, 24, 22))

    d_m = ImageDraw.Draw(im_myc)
    for h in highways:
        p0x, _, p0z, p1x, _, p1z, flux, guild = h
        a = to_px(p0x, p0z)
        b = to_px(p1x, p1z)
        col = (255, 196, 62) if guild == 1 else (48, 228, 255)
        w = max(1, min(4, int(round(1.0 + flux * 2.2))))
        d_m.line([a, b], fill=col, width=w)

    # Compose 2-panel sheet with dark header & legend
    pad, hdr, lbl = 14, 38, 26
    canvas = Image.new("RGB", (pad * 3 + pw * 2, hdr + lbl + ph + pad * 2), (18, 21, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 11),
        f"CYBRVYBE Forest 02 - Yosemite Ecology ({len(trees)} trees: Pine={counts[0]} Cedar={counts[1]} Oak={counts[2]} Alder={counts[3]}) & Mycelium ({n_ecto} Ecto / {n_sapro} Sapro)",
        fill=(235, 240, 246),
    )
    for idx, (title, im) in enumerate([
        ("Canopy Census on SV18 Hillshade (Green=Pine, Amber=Cedar, Gold=Oak, Mint=Alder)", im_trees),
        ("3D Wood-Wide Web Mycelium Highways (Cyan=Ectomycorrhizal, Gold=Saprotrophic)", im_myc),
    ]):
        ox = pad + idx * (pw + pad)
        oy = hdr + pad
        draw.rectangle([ox, oy, ox + pw, oy + lbl - 2], fill=(30, 35, 43))
        draw.text((ox + 8, oy + 6), title, fill=(224, 232, 240))
        canvas.paste(im, (ox, oy + lbl))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_png = args.out_dir / "02_ecology_and_mycelium_map.png"
    canvas.save(out_png)
    print(
        f"[PASS] 02_ecology_and_mycelium_map | height={nx}x{ny} trees={len(trees)} "
        f"highways={len(highways)} (ecto={n_ecto}, sapro={n_sapro}) ({time.perf_counter()-t0:.2f}s) -> {out_png}"
    )
    if args.show and sys.platform == "win32":
        os.startfile(str(out_png))  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
