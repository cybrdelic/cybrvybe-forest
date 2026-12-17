"""Pure-Physics PBR Texture Assembly for Yosemite Forest.

Zero external photogrammetry bark scans and zero dependencies on other scenes (Isla Vista):
  - Bark: Simulature Gate-3 continuum fracture rhytidome (`bark_gate3`, 2048^2)
  - Surfaces (decomposed granite earth, mineral gravel, weathered bridge timber):
    synthesized natively on GPU via `simulature.matter.architectural` into a local cache!
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from simulature.matter import (
    gen_coastal_sand,
    gen_roof_gravel,
    gen_wood_fence_and_shakes,
)
from mesh_builder import png_bytes_from_img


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


def make_bark_textures(bark_dir: Path) -> tuple[bytes, bytes, bytes, bytes, bytes, bytes, bytes, np.ndarray]:
    """Build 2048^2 pure-physics Simulature Gate-3 bark PBR textures across Pine, Incense Cedar & Black Oak."""
    N = 2048
    alb_srgb = np.asarray(Image.open(bark_dir / "bark_albedo.png").convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ao_np = np.asarray(Image.open(bark_dir / "bark_ao.png").convert("L").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    rgh_np = np.asarray(Image.open(bark_dir / "bark_rough.png").convert("L").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    bark_disp = np.asarray(Image.open(bark_dir / "bark_macro_disp16.png").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 65535.0
    n_base = np.asarray(Image.open(bark_dir / "bark_normal.png").convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
    n_base[..., 1] = -n_base[..., 1]
    n_base /= np.maximum(np.linalg.norm(n_base, axis=-1, keepdims=True), 1e-6)

    # 1) Ponderosa Pine: toasted chestnut-cinnamon & silver-ash jigsaw plates
    a_lin = np.power(np.clip(alb_srgb, 0.0, 1.0), 2.2)
    ao_boost = 0.58 + 0.42 * ao_np[..., None]
    a_lin_cal = np.clip(a_lin * 0.64 * ao_boost * np.array([1.06, 0.94, 0.84], dtype=np.float32), 0.004, 0.82)
    alb_b = png_bytes_from_img(Image.fromarray((np.power(a_lin_cal, 1.0 / 2.2) * 255.0).round().astype(np.uint8), mode="RGB"))
    nrm_b = png_bytes_from_img(Image.fromarray((np.clip(n_base * 0.5 + 0.5, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB"))

    mr = np.zeros((N, N, 3), dtype=np.uint8)
    mr[..., 1] = (np.clip(rgh_np, 0.85, 0.99) * 255.0).round().astype(np.uint8)
    mr_b = png_bytes_from_img(Image.fromarray(mr, mode="RGB"))

    # 2) Incense Cedar (2048^2): crisp longitudinal fibrous cinnamon bark
    ced_alb_src = np.concatenate([a_lin_cal[:, ::2, :], a_lin_cal[:, ::2, :]], axis=1)
    ced_ao_src = np.concatenate([ao_np[:, ::2], ao_np[:, ::2]], axis=1)
    ced_nrm_src = np.concatenate([n_base[:, ::2, :], n_base[:, ::2, :]], axis=1).copy()
    ced_luma = 0.299 * ced_alb_src[..., 0] + 0.587 * ced_alb_src[..., 1] + 0.114 * ced_alb_src[..., 2]
    ced_lin = np.stack([
        np.clip((ced_alb_src[..., 0] * 0.62 + ced_luma * 0.38) * 1.18 * (0.52 + 0.48 * ced_ao_src), 0.003, 0.72),
        np.clip((ced_alb_src[..., 1] * 0.58 + ced_luma * 0.42) * 0.78 * (0.50 + 0.50 * ced_ao_src), 0.002, 0.48),
        np.clip((ced_alb_src[..., 2] * 0.55 + ced_luma * 0.45) * 0.56 * (0.48 + 0.52 * ced_ao_src), 0.001, 0.32),
    ], axis=-1).astype(np.float32)
    ced_b = png_bytes_from_img(Image.fromarray((np.power(ced_lin, 1.0 / 2.2) * 255.0).round().astype(np.uint8), mode="RGB"))
    ced_nrm_src[..., 0] *= 1.35
    ced_nrm_src[..., 1] *= 0.65
    ced_nrm_src /= np.maximum(np.linalg.norm(ced_nrm_src, axis=-1, keepdims=True), 1e-6)
    ced_nrm_b = png_bytes_from_img(Image.fromarray((np.clip(ced_nrm_src * 0.5 + 0.5, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB"))

    # 3) California Black Oak & Riparian Alder (2048^2): weathered charcoal-taupe fissured hardwood bark
    oak_luma = 0.299 * a_lin[..., 0] + 0.587 * a_lin[..., 1] + 0.114 * a_lin[..., 2]
    oak_ao = 0.46 + 0.54 * ao_np
    oak_lin = np.stack([
        np.clip((oak_luma * 0.82 + a_lin[..., 0] * 0.18) * 0.34 * oak_ao, 0.003, 0.50),
        np.clip((oak_luma * 0.84 + a_lin[..., 1] * 0.16) * 0.32 * oak_ao, 0.003, 0.48),
        np.clip((oak_luma * 0.86 + a_lin[..., 2] * 0.14) * 0.29 * oak_ao, 0.003, 0.44),
    ], axis=-1).astype(np.float32)
    oak_b = png_bytes_from_img(Image.fromarray((np.power(oak_lin, 1.0 / 2.2) * 255.0).round().astype(np.uint8), mode="RGB"))
    oak_nrm = n_base.copy()
    oak_nrm[..., 0] *= 1.15
    oak_nrm[..., 1] *= 1.25
    oak_nrm /= np.maximum(np.linalg.norm(oak_nrm, axis=-1, keepdims=True), 1e-6)
    oak_nrm_b = png_bytes_from_img(Image.fromarray((np.clip(oak_nrm * 0.5 + 0.5, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB"))

    return alb_b, nrm_b, mr_b, ced_b, ced_nrm_b, oak_b, oak_nrm_b, bark_disp


def make_deadwood_texture(bark_dir: Path) -> bytes:
    alb = np.asarray(Image.open(bark_dir / "bark_albedo.png").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    luma = 0.299 * alb[..., 0] + 0.587 * alb[..., 1] + 0.114 * alb[..., 2]
    desat = luma[..., None] * np.array([0.82, 0.78, 0.72], dtype=np.float32) + alb * 0.18
    out = np.clip((desat ** 1.25) * 0.56, 0.02, 0.78)
    return png_bytes_from_img(Image.fromarray((out * 255.0).round().astype(np.uint8), mode="RGB"))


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


def make_forest_floor_textures(surface_cache: Path) -> tuple[bytes, bytes]:
    """2048^2 Sierra decomposed-granite dirt, fine mineral gravel & 48k crisp fallen pine needles."""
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
    n_u8 = (np.clip(nrm * 0.5 + 0.5, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return (
        png_bytes_from_img(Image.fromarray((alb * 255.0).round().astype(np.uint8), mode="RGB")),
        png_bytes_from_img(Image.fromarray(n_u8, mode="RGB")),
    )


def make_granite_textures(surface_cache: Path) -> tuple[bytes, bytes]:
    """1024^2 salt-and-pepper Yosemite granodiorite with fractured crevices & fine mineral detail."""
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
    n_u8 = (np.clip(nrm * 0.5 + 0.5, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return (
        png_bytes_from_img(Image.fromarray((np.clip(rgb, 0, 1) * 255.0).round().astype(np.uint8), mode="RGB")),
        png_bytes_from_img(Image.fromarray(n_u8, mode="RGB")),
    )
