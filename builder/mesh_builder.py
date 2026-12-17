"""Reusable glTF geometry builders, spatial BLAS tile grids, normals & ecological field sampler."""
from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image


def sim_to_yup(pts: np.ndarray) -> np.ndarray:
    """Convert Simulature Z-up (x, y, z) -> glTF/CybrVybe Y-up (x, z, -y)."""
    out = np.empty_like(pts, dtype=np.float32)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 2]
    out[..., 2] = -pts[..., 1]
    return out


class SpatialMeshGrid:
    """Packs world-space geometry into tight non-overlapping (cell_m x cell_m) spatial BLAS tiles!
    Eliminates giant valley-wide overlapping BLASes AND slashes 18,000+ ground TLAS instances down to ~100 tight tiles!"""

    def __init__(self, prefix: str, mat_idx: int, cell_m: float = 20.0):
        self.prefix = prefix
        self.mat_idx = mat_idx
        self.cell_m = float(cell_m)
        self.cells: dict[tuple[int, int], MeshBuilder] = {}

    def get(self, x: float, y: float) -> MeshBuilder:
        k = (int(math.floor(x / self.cell_m)), int(math.floor(y / self.cell_m)))
        mb = self.cells.get(k)
        if mb is None:
            mb = MeshBuilder(f"{self.prefix}_{k[0]}_{k[1]}", self.mat_idx, recenter=True)
            self.cells[k] = mb
        return mb

    def builders(self) -> list[MeshBuilder]:
        return [mb for mb in self.cells.values() if mb.vcount > 0]


class MeshBuilder:
    def __init__(self, name: str, mat_idx: int, recenter: bool = False):
        self.name = name
        self.mat_idx = mat_idx
        self.recenter = recenter
        self.pos: list[np.ndarray] = []
        self.nrm: list[np.ndarray] = []
        self.uv: list[np.ndarray] = []
        self.col: list[np.ndarray] = []
        self.idx: list[np.ndarray] = []
        self.vcount = 0

    def add_chunk(
        self,
        p: np.ndarray,
        n: np.ndarray,
        u: np.ndarray,
        tri: np.ndarray,
        c: np.ndarray | None = None,
    ) -> None:
        if len(p) == 0 or len(tri) == 0:
            return
        self.pos.append(p.astype(np.float32, copy=False))
        self.nrm.append(n.astype(np.float32, copy=False))
        self.uv.append(u.astype(np.float32, copy=False))
        if c is None:
            self.col.append(np.ones((len(p), 4), dtype=np.float32))
        elif c.shape[-1] == 3:
            c4 = np.ones((len(p), 4), dtype=np.float32)
            c4[:, :3] = c
            self.col.append(c4)
        else:
            self.col.append(c.astype(np.float32, copy=False))
        self.idx.append(tri.astype(np.uint32, copy=False) + self.vcount)
        self.vcount += len(p)

    def finalize(self):
        if self.vcount == 0:
            return None
        P = np.concatenate(self.pos, axis=0)
        N = np.concatenate(self.nrm, axis=0)
        U = np.concatenate(self.uv, axis=0)
        C = np.concatenate(self.col, axis=0)
        I = np.concatenate(self.idx, axis=0)
        ln = np.linalg.norm(N, axis=-1, keepdims=True)
        N = np.where(ln > 1e-6, N / np.maximum(ln, 1e-6), np.array([0.0, 1.0, 0.0], np.float32))
        return P, N, U, C, I


def compute_smooth_normals(P: np.ndarray, I: np.ndarray) -> np.ndarray:
    N = np.zeros_like(P, dtype=np.float32)
    tris = I.reshape(-1, 3)
    v0, v1, v2 = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(N, tris[:, 0], fn)
    np.add.at(N, tris[:, 1], fn)
    np.add.at(N, tris[:, 2], fn)
    ln = np.linalg.norm(N, axis=-1, keepdims=True)
    return np.where(ln > 1e-7, N / np.maximum(ln, 1e-7), np.array([0.0, 1.0, 0.0], np.float32))


def png_bytes_from_img(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=False, compress_level=3)
    return buf.getvalue()


def quat_from_basis(rx: np.ndarray, ry: np.ndarray, rz: np.ndarray) -> list[float]:
    r00, r01, r02 = float(rx[0]), float(ry[0]), float(rz[0])
    r10, r11, r12 = float(rx[1]), float(ry[1]), float(rz[1])
    r20, r21, r22 = float(rx[2]), float(ry[2]), float(rz[2])
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r00 - r11 - r22))
        qw, qx, qy, qz = (r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s
    elif r11 > r22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r11 - r00 - r22))
        qw, qx, qy, qz = (r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r22 - r00 - r11))
        qw, qx, qy, qz = (r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s
    inv = 1.0 / max(math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw), 1e-12)
    return [round(qx * inv, 5), round(qy * inv, 5), round(qz * inv, 5), round(qw * inv, 5)]


class EcoFieldSampler:
    """Fast vectorized & scalar bilinear sampler for all 160x160 simulated ecosystem fields."""

    def __init__(self, data) -> None:
        eb = data["eco_bounds"]
        self.x0, self.x1, self.y0, self.y1 = float(eb[0]), float(eb[1]), float(eb[2]), float(eb[3])
        self.fields: dict[str, np.ndarray] = {}
        for key in (
            "soil_W", "soil_N", "duff_D", "rockiness_R", "north_aspect", "ground_light",
            "cov_riparian", "cov_moss", "cov_fern", "cov_shrub",
            "cov_flw_rip", "cov_flw_mdw", "cov_grass_green", "cov_grass_gold",
            "M_ecto_2d", "M_sapro_2d",
        ):
            self.fields[key] = data[key].astype(np.float32)
        self.gy, self.gx = self.fields["soil_W"].shape

    def sample(self, key: str, x: float, y: float) -> float:
        a = self.fields[key]
        fx = (x - self.x0) / (self.x1 - self.x0) * (self.gx - 1)
        fy = (y - self.y0) / (self.y1 - self.y0) * (self.gy - 1)
        fx = max(0.0, min(self.gx - 1.001, fx))
        fy = max(0.0, min(self.gy - 1.001, fy))
        ix, iy = int(fx), int(fy)
        wx, wy = fx - ix, fy - iy
        return (
            (1.0 - wx) * (1.0 - wy) * float(a[iy, ix])
            + wx * (1.0 - wy) * float(a[iy, ix + 1])
            + (1.0 - wx) * wy * float(a[iy + 1, ix])
            + wx * wy * float(a[iy + 1, ix + 1])
        )

    def sample_vec(self, key: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        a = self.fields[key]
        fx = np.clip((x - self.x0) / (self.x1 - self.x0) * (self.gx - 1), 0.0, self.gx - 1.001)
        fy = np.clip((y - self.y0) / (self.y1 - self.y0) * (self.gy - 1), 0.0, self.gy - 1.001)
        ix, iy = fx.astype(np.int32), fy.astype(np.int32)
        wx, wy = (fx - ix).astype(np.float32), (fy - iy).astype(np.float32)
        return (
            (1.0 - wx) * (1.0 - wy) * a[iy, ix]
            + wx * (1.0 - wy) * a[iy, ix + 1]
            + (1.0 - wx) * wy * a[iy + 1, ix]
            + wx * wy * a[iy + 1, ix + 1]
        ).astype(np.float32)

    def importance_sample_xy(
        self,
        weight_grid: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,
        x_lim: tuple[float, float] | None = None,
        y_lim: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample (x, y) strictly proportional to a real simulated 2D ecological competition field!"""
        w = np.maximum(0.0, weight_grid.copy())
        if x_lim is not None or y_lim is not None:
            xs_g = np.linspace(self.x0, self.x1, self.gx, dtype=np.float32)
            ys_g = np.linspace(self.y0, self.y1, self.gy, dtype=np.float32)
            XX, YY = np.meshgrid(xs_g, ys_g)
            if x_lim is not None:
                w *= ((XX >= x_lim[0]) & (XX <= x_lim[1]))
            if y_lim is not None:
                w *= ((YY >= y_lim[0]) & (YY <= y_lim[1]))
        flat = w.ravel().astype(np.float64)
        s = flat.sum()
        if s <= 1e-9 or n_samples <= 0:
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        flat /= s
        idxs = rng.choice(self.gx * self.gy, size=n_samples, replace=True, p=flat)
        iy, ix = np.divmod(idxs, self.gx)
        dx = (self.x1 - self.x0) / float(self.gx - 1)
        dy = (self.y1 - self.y0) / float(self.gy - 1)
        xs = self.x0 + (ix + rng.uniform(-0.5, 0.5, size=n_samples)) * dx
        ys = self.y0 + (iy + rng.uniform(-0.5, 0.5, size=n_samples)) * dy
        return xs.astype(np.float32), ys.astype(np.float32)

