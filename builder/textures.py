"""Pure-Physics PBR Texture Assembly for Yosemite Forest (v26 — Simulature v0.3.0).

Zero external photogrammetry bark scans and zero dependencies on other scenes (Isla Vista):
  - Bark: Native 2048^2 Simulature v0.3.0 continuum fracture rhytidome per Sierra species
    (`ponderosa_pine`, `incense_cedar`, `black_oak`, `white_alder`) with per-species normals,
    metallic-roughness, crevice AO, and 16-bit macro silhouette displacement.
  - Surfaces (decomposed granite earth, alpine granite, deadwood nurse logs, bridge timber):
    synthesized natively on GPU via `simulature.matter` and coupled with `simulature.climate`
    GPU Sierra moisture/moss/UV weathering.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from simulature.climate import ClimateConfig, apply_climate_weathering, solve_climate_fields
from simulature.matter import (
    gen_coastal_sand,
    gen_roof_gravel,
    gen_wood_fence_and_shakes,
    generate_bark_suite,
)
from mesh_builder import png_bytes_from_img

SIERRA_BARK_SPECIES: tuple[str, ...] = (
    "ponderosa_pine",
    "incense_cedar",
    "black_oak",
    "white_alder",
)


def ensure_simulature_surfaces(surface_cache: Path, simulature_out: Path) -> Path:
    """Synthesize native 2K Simulature surfaces on demand into a scene-local cache (zero cross-scene paths!)."""
    surface_cache.mkdir(parents=True, exist_ok=True)
    if not (surface_cache / "wood_fence_weathered_2k_albedo.png").is_file():
        gen_wood_fence_and_shakes(surface_cache, simulature_out)
    if not (surface_cache / "coastal_sand_2k_albedo.png").is_file():
        gen_coastal_sand(surface_cache)
    if not (surface_cache / "roof_gravel_2k_albedo.png").is_file():
        gen_roof_gravel(surface_cache)
    return surface_cache


def ensure_simulature_bark_suite(bark_suite_dir: Path, res: int = 2048) -> Path:
    """Ensure all 4 native Sierra bark packs exist (synthesizing missing species on GPU via simulature v0.3.0)."""
    bark_suite_dir.mkdir(parents=True, exist_ok=True)
    missing = tuple(
        sp
        for sp in SIERRA_BARK_SPECIES
        if not (
            (bark_suite_dir / sp / "basecolor.png").is_file()
            and (bark_suite_dir / sp / "normalGL.png").is_file()
            and (bark_suite_dir / sp / "roughness.png").is_file()
            and (bark_suite_dir / sp / "ao.png").is_file()
            and (bark_suite_dir / sp / "macro_disp16.png").is_file()
        )
    )
    if missing:
        print(f"[Yosemite Forest Textures] Synthesizing native {res}^2 Simulature v0.3.0 barks: {missing}")
        generate_bark_suite(
            bark_suite_dir,
            species=missing,
            res=res,
            seed=404,
            export_macro_disp=True,
            export_mechanics=True,
        )
    return bark_suite_dir


def build_sierra_climate_fields(size: int = 256, seed: int = 7404) -> dict[str, np.ndarray]:
    """Solve periodic GPU Sierra Nevada moisture/moss/solar weathering fields for natural surface variation."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.rfftfreq(size)[None, :]
    f2 = fx * fx + fy * fy
    raw = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    g_mac = np.exp(-2.0 * (math.pi ** 2) * (14.0 ** 2) * f2).astype(np.float32)
    g_med = np.exp(-2.0 * (math.pi ** 2) * (4.5 ** 2) * f2).astype(np.float32)
    h = (
        np.fft.irfft2(np.fft.rfft2(raw) * g_mac, s=(size, size)) * 1.4
        + np.fft.irfft2(np.fft.rfft2(rng.normal(0.0, 1.0, (size, size)).astype(np.float32)) * g_med, s=(size, size)) * 0.45
    ).astype(np.float32)
    h = (h - h.mean()) / max(float(h.std()), 1e-5) * 0.42
    canopy = np.clip(0.55 + 0.30 * np.sin(np.linspace(0.0, 2.0 * math.pi, size))[:, None], 0.15, 0.90).astype(np.float32)
    cfg = ClimateConfig(
        wind_dir_deg=245.0,
        wind_speed_ms=5.8,
        annual_precip_mm=980.0,
        coastal_salinity=0.0,
        mean_temp_c=9.5,
        years=45.0,
        cell_size_m=0.35,
    )
    fields = solve_climate_fields(h, cfg=cfg, canopy_cover=canopy, runoff_steps=40)
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in fields.items()}


def _load_native_bark_pack(
    sp_dir: Path,
    *,
    N: int,
    gain: tuple[float, float, float],
    ao_floor: float,
    rgh_range: tuple[float, float],
) -> tuple[bytes, bytes, bytes, np.ndarray]:
    """Load one native Simulature v0.3.0 bark species pack (OpenGL normalGL.png -> glTF without Y-flip!)."""
    alb_srgb = np.asarray(Image.open(sp_dir / "basecolor.png").convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ao_np = np.asarray(Image.open(sp_dir / "ao.png").convert("L").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    rgh_np = np.asarray(Image.open(sp_dir / "roughness.png").convert("L").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    disp_np = np.asarray(Image.open(sp_dir / "macro_disp16.png").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 65535.0
    n_gl = np.asarray(Image.open(sp_dir / "normalGL.png").convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
    n_gl /= np.maximum(np.linalg.norm(n_gl, axis=-1, keepdims=True), 1e-6)

    a_lin = np.power(np.clip(alb_srgb, 0.0, 1.0), 2.2)
    ao_boost = ao_floor + (1.0 - ao_floor) * ao_np[..., None]
    gain_arr = np.array(gain, dtype=np.float32)
    a_cal = np.clip(a_lin * ao_boost * gain_arr, 0.004, 0.85)
    alb_b = png_bytes_from_img(Image.fromarray((np.power(a_cal, 1.0 / 2.2) * 255.0).round().astype(np.uint8), mode="RGB"))
    nrm_b = png_bytes_from_img(Image.fromarray((np.clip(n_gl * 0.5 + 0.5, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB"))

    mr = np.zeros((N, N, 3), dtype=np.uint8)
    mr[..., 1] = (np.clip(rgh_np, rgh_range[0], rgh_range[1]) * 255.0).round().astype(np.uint8)
    mr_b = png_bytes_from_img(Image.fromarray(mr, mode="RGB"))
    return alb_b, nrm_b, mr_b, disp_np


def make_bark_textures(bark_suite_dir: Path) -> dict[str, object]:
    """Build native 2048^2 Simulature v0.3.0 bark PBR textures across Ponderosa, Incense Cedar, Black Oak & White Alder."""
    N = 2048
    pine_alb, pine_nrm, pine_mr, pine_disp = _load_native_bark_pack(
        bark_suite_dir / "ponderosa_pine",
        N=N,
        gain=(0.82, 0.74, 0.66),
        ao_floor=0.58,
        rgh_range=(0.82, 0.98),
    )
    cedar_alb, cedar_nrm, cedar_mr, _ = _load_native_bark_pack(
        bark_suite_dir / "incense_cedar",
        N=N,
        gain=(0.94, 0.76, 0.62),
        ao_floor=0.52,
        rgh_range=(0.84, 0.99),
    )
    oak_alb, oak_nrm, oak_mr, _ = _load_native_bark_pack(
        bark_suite_dir / "black_oak",
        N=N,
        gain=(0.82, 0.80, 0.78),
        ao_floor=0.48,
        rgh_range=(0.84, 0.99),
    )
    alder_alb, alder_nrm, alder_mr, _ = _load_native_bark_pack(
        bark_suite_dir / "white_alder",
        N=N,
        gain=(0.88, 0.87, 0.84),
        ao_floor=0.62,
        rgh_range=(0.76, 0.95),
    )
    return {
        "ponderosa": (pine_alb, pine_nrm, pine_mr),
        "cedar": (cedar_alb, cedar_nrm, cedar_mr),
        "oak": (oak_alb, oak_nrm, oak_mr),
        "alder": (alder_alb, alder_nrm, alder_mr),
        "ponderosa_disp": pine_disp,
    }


def make_deadwood_texture(bark_suite_dir: Path, climate_fields: dict[str, np.ndarray] | None = None) -> bytes:
    """Weathered silver-grey Sierra deadwood & fallen nurse logs with GPU climate moss/bleaching."""
    src_p = bark_suite_dir / "ponderosa_pine" / "basecolor.png"
    alb = np.asarray(Image.open(src_p).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    luma = 0.299 * alb[..., 0] + 0.587 * alb[..., 1] + 0.114 * alb[..., 2]
    desat = luma[..., None] * np.array([0.82, 0.78, 0.72], dtype=np.float32) + alb * 0.18
    out_lin = np.power(np.clip((desat ** 1.25) * 0.58, 0.015, 0.78), 2.2)
    if climate_fields is not None:
        rgh = np.full((1024, 1024), 0.90, dtype=np.float32)
        ao = np.clip(0.45 + 0.55 * luma, 0.20, 1.0).astype(np.float32)
        w = apply_climate_weathering(out_lin, rgh, ao, climate_fields, strength=0.42, porosity=0.72)
        out_lin = w["albedo_lin"].detach().cpu().numpy()
    out_srgb = np.power(np.clip(out_lin, 0.004, 0.85), 1.0 / 2.2)
    return png_bytes_from_img(Image.fromarray((out_srgb * 255.0).round().astype(np.uint8), mode="RGB"))


def make_timber_textures(surface_cache: Path, bark_dir: Path) -> tuple[bytes, bytes, bytes]:
    N = 1024
    w_alb_p = surface_cache / "wood_fence_weathered_2k_albedo.png"
    w_nrm_p = surface_cache / "wood_fence_weathered_2k_normal.png"
    w_mr_p = surface_cache / "wood_fence_weathered_2k_mr.png"
    if w_alb_p.is_file():
        a_srgb = np.asarray(Image.open(w_alb_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        a_lin = np.clip(np.power(np.clip(a_srgb, 0.0, 1.0), 2.2) * 0.44 * np.array([1.10, 0.94, 0.76], dtype=np.float32), 0.008, 0.85)
        alb_b = png_bytes_from_img(Image.fromarray((np.power(a_lin, 1.0 / 2.2) * 255.0).round().astype(np.uint8), mode="RGB"))
        n_np = np.asarray(Image.open(w_nrm_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
        n_np[..., 1] = -n_np[..., 1]
        n_np /= np.maximum(np.linalg.norm(n_np, axis=-1, keepdims=True), 1e-6)
        nrm_b = png_bytes_from_img(Image.fromarray((np.clip(n_np * 0.5 + 0.5, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB"))
        mr_np = np.asarray(Image.open(w_mr_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.uint8).copy()
        mr_np[..., 1] = np.clip(mr_np[..., 1], 212, 248)
        mr_np[..., 2] = 0
        return alb_b, nrm_b, png_bytes_from_img(Image.fromarray(mr_np, mode="RGB"))
    mr = np.zeros((N, N, 3), dtype=np.uint8)
    mr[..., 1] = 230
    return (
        make_deadwood_texture(bark_dir),
        png_bytes_from_img(Image.fromarray(np.full((N, N, 3), [128, 128, 255], np.uint8), mode="RGB")),
        png_bytes_from_img(Image.fromarray(mr, mode="RGB")),
    )


def make_forest_floor_textures(
    surface_cache: Path,
    climate_fields: dict[str, np.ndarray] | None = None,
) -> tuple[bytes, bytes]:
    """2048^2 Sierra decomposed-granite dirt, fine mineral gravel, 48k pine needles & GPU climate moisture."""
    N = 2048
    rng = np.random.default_rng(7031)
    sand_alb_p = surface_cache / "coastal_sand_2k_albedo.png"
    sand_nrm_p = surface_cache / "coastal_sand_2k_normal.png"
    grav_alb_p = surface_cache / "roof_gravel_2k_albedo.png"
    grav_nrm_p = surface_cache / "roof_gravel_2k_normal.png"

    s_alb = np.asarray(Image.open(sand_alb_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    g_alb = np.asarray(Image.open(grav_alb_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    s_nrm = np.asarray(Image.open(sand_nrm_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
    g_nrm = np.asarray(Image.open(grav_nrm_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
    s_luma = (0.299 * s_alb[..., 0] + 0.587 * s_alb[..., 1] + 0.114 * s_alb[..., 2]).mean()
    g_luma = (0.299 * g_alb[..., 0] + 0.587 * g_alb[..., 1] + 0.114 * g_alb[..., 2]).mean()
    s_alb = np.clip(s_alb * (0.68 / max(s_luma, 0.1)), 0.12, 0.96)
    g_alb = np.clip(g_alb * (0.66 / max(g_luma, 0.1)), 0.10, 0.96)
    alb = s_alb * 0.55 + g_alb * 0.45
    nrm = s_nrm * 0.45 + g_nrm * 0.55
    nrm[..., 1] = -nrm[..., 1]

    speck = rng.random((N, N))
    alb[speck > 0.94] = np.clip(alb[speck > 0.94] * 1.24, 0.10, 0.96)
    alb[speck < 0.08] = np.clip(alb[speck < 0.08] * 0.68, 0.06, 0.90)

    needles = np.zeros((N, N), dtype=np.float32)
    n_strokes = 48000
    sx, sy = rng.integers(0, N, size=n_strokes), rng.integers(0, N, size=n_strokes)
    ang, lens = rng.uniform(0.0, 2.0 * math.pi, size=n_strokes), rng.integers(10, 28, size=n_strokes)
    ca, sa = np.cos(ang), np.sin(ang)
    for step in range(28):
        m = step < lens
        px = (sx[m] + np.round(ca[m] * step).astype(np.int32)) % N
        py = (sy[m] + np.round(sa[m] * step).astype(np.int32)) % N
        needles[py, px] = np.minimum(1.0, needles[py, px] + 0.40)
    needles = 0.60 * needles + 0.10 * (np.roll(needles, 1, 0) + np.roll(needles, -1, 0) + np.roll(needles, 1, 1) + np.roll(needles, -1, 1))
    alb[..., 0] = np.clip(alb[..., 0] * (1.0 - 0.22 * needles) + 0.34 * needles, 0.08, 0.98)
    alb[..., 1] = np.clip(alb[..., 1] * (1.0 - 0.26 * needles) + 0.20 * needles, 0.07, 0.97)
    alb[..., 2] = np.clip(alb[..., 2] * (1.0 - 0.34 * needles) + 0.07 * needles, 0.05, 0.95)

    gx_n = (np.roll(needles, -1, axis=1) - np.roll(needles, 1, axis=1)) * 2.2
    gy_n = (np.roll(needles, -1, axis=0) - np.roll(needles, 1, axis=0)) * 2.2
    nrm[..., 0] -= gx_n
    nrm[..., 1] += gy_n
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    if climate_fields is not None:
        alb_lin = np.power(np.clip(alb, 0.0, 1.0), 2.2)
        ao_f = np.clip(0.55 + 0.45 * (1.0 - needles * 0.65), 0.25, 1.0).astype(np.float32)
        rgh_f = np.full((N, N), 0.94, dtype=np.float32)
        w = apply_climate_weathering(alb_lin, rgh_f, ao_f, climate_fields, strength=0.34, porosity=0.68)
        alb = np.power(np.clip(w["albedo_lin"].detach().cpu().numpy(), 0.004, 0.98), 1.0 / 2.2)
    n_u8 = (np.clip(nrm * 0.5 + 0.5, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return (
        png_bytes_from_img(Image.fromarray((alb * 255.0).round().astype(np.uint8), mode="RGB")),
        png_bytes_from_img(Image.fromarray(n_u8, mode="RGB")),
    )


def make_granite_textures(
    surface_cache: Path,
    climate_fields: dict[str, np.ndarray] | None = None,
) -> tuple[bytes, bytes]:
    """1024^2 salt-and-pepper Yosemite granodiorite with fractured crevices & GPU climate crevice moss."""
    N = 1024
    rng = np.random.default_rng(8821)
    grav_alb_p = surface_cache / "roof_gravel_2k_albedo.png"
    grav_nrm_p = surface_cache / "roof_gravel_2k_normal.png"

    fy = np.fft.fftfreq(N)[:, None]
    fx = np.fft.rfftfreq(N)[None, :]
    f2 = fx * fx + fy * fy

    def fft_noise(sigma: float) -> np.ndarray:
        raw = rng.normal(0.0, 1.0, (N, N)).astype(np.float32)
        g = np.exp(-2.0 * (math.pi ** 2) * (sigma ** 2) * f2).astype(np.float32)
        out = np.fft.irfft2(np.fft.rfft2(raw) * g, s=(N, N)).astype(np.float32)
        return out / (float(out.std()) + 1e-6)

    n_mac, n_med, n_crk, n_grn = fft_noise(36.0), fft_noise(11.0), fft_noise(6.5), fft_noise(1.1)
    cracks = np.exp(-((np.abs(n_crk) / 0.14) ** 2))
    speck = rng.random((N, N))
    biotite = (speck < 0.15).astype(np.float32)
    quartz = (speck > 0.86).astype(np.float32)
    base = np.clip(0.42 + 0.09 * n_mac + 0.06 * n_med + 0.04 * n_grn - 0.15 * biotite + 0.15 * quartz - 0.20 * cracks, 0.06, 0.84)
    rgb = np.stack([base * 1.02, base * 1.00, base * 0.97], axis=-1)
    h = np.clip(0.5 + 0.25 * n_mac + 0.16 * n_med + 0.08 * n_grn - 0.26 * cracks, 0.0, 1.0)
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 6.5
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 6.5
    nrm = np.stack([-gx, gy, np.ones_like(h)], axis=-1).astype(np.float32)
    if grav_alb_p.is_file() and grav_nrm_p.is_file():
        g_a = np.asarray(Image.open(grav_alb_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        g_l = 0.299 * g_a[..., 0] + 0.587 * g_a[..., 1] + 0.114 * g_a[..., 2]
        g_n = np.asarray(Image.open(grav_nrm_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
        g_n[..., 1] = -g_n[..., 1]
        rgb = np.clip(rgb * (0.72 + 0.56 * g_l[..., None]), 0.05, 0.88)
        nrm = nrm * 0.65 + g_n * 0.55
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    if climate_fields is not None:
        rgb_lin = np.power(np.clip(rgb, 0.0, 1.0), 2.2)
        ao_g = np.clip(1.0 - 0.65 * cracks, 0.20, 1.0).astype(np.float32)
        rgh_g = np.full((N, N), 0.88, dtype=np.float32)
        w = apply_climate_weathering(rgb_lin, rgh_g, ao_g, climate_fields, strength=0.30, porosity=0.45)
        rgb = np.power(np.clip(w["albedo_lin"].detach().cpu().numpy(), 0.004, 0.90), 1.0 / 2.2)
    n_u8 = (np.clip(nrm * 0.5 + 0.5, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return (
        png_bytes_from_img(Image.fromarray((np.clip(rgb, 0, 1) * 255.0).round().astype(np.uint8), mode="RGB")),
        png_bytes_from_img(Image.fromarray(n_u8, mode="RGB")),
    )
