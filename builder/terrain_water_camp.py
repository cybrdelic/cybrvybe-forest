"""Yosemite Valley terrain mesh, alpine creek, granite boulders, arched timber bridge, camp props & X-Ray bedrock."""
from __future__ import annotations

import math

import numpy as np

from simulature.terrain import (
    UnifiedRootUpliftTerrain,
    creek_center_y,
    creek_center_y_vec,
    creek_half_width,
    creek_half_width_vec,
    trail_center_x,
)
from simulature.terrain.uplift_hydrology import (
    creek_water_height_sim,
    creek_water_height_vec,
)
from mesh_builder import (
    EcoFieldSampler,
    MeshBuilder,
    SpatialMeshGrid,
    compute_smooth_normals,
    sim_to_yup,
)


def build_terrain_stream_bridge_and_peaks(
    terrain: UnifiedRootUpliftTerrain,
    eco: EcoFieldSampler,
    mb_floor: MeshBuilder,
    mb_water: MeshBuilder,
    mb_peaks: MeshBuilder,
    mb_bridge_deck: MeshBuilder,
    mb_bridge_logs: MeshBuilder,
    grid_rocks: SpatialMeshGrid,
    grid_cobbles: SpatialMeshGrid,
    mb_log: MeshBuilder,
    mb_tent: MeshBuilder,
    mb_lantern: MeshBuilder,
    mb_bedrock: MeshBuilder,
    mb_watertable: MeshBuilder,
) -> list[tuple[float, float, float]]:
    """
    Build adaptive high-res valley floor (~0.38m resolution in creek & cathedral -> smooth root mounds & rocky banks!),
    riffled alpine mountain stream + emergent mossy stream boulders + whitewater foam wakes + swept cedar bridge!
    Returns list of emergent stream boulder (x, y, rad) positions.
    """
    # Non-uniform adaptive spacing: ultra-crisp ~0.38m quads across focal valley & creek, smoothly coarsening to outer rims!
    xs = np.unique(np.concatenate([
        np.linspace(-150.0, -44.0, 34, dtype=np.float32),
        np.linspace(-44.0, 44.0, 215, dtype=np.float32),
        np.linspace(44.0, 150.0, 34, dtype=np.float32),
    ]))
    ys = np.unique(np.concatenate([
        np.linspace(-52.0, -34.0, 18, dtype=np.float32),
        np.linspace(-34.0, 48.0, 205, dtype=np.float32),
        np.linspace(48.0, 198.0, 48, dtype=np.float32),
    ]))
    NX, NY = len(xs) - 1, len(ys) - 1
    XX, YY = np.meshgrid(xs, ys)
    ZZ = terrain.sample_vec(XX, YY)

    # Evaluate ALL ecological fields vectorized across the exact high-res terrain grid (ZERO fake sine patches!)
    W_v = eco.sample_vec("soil_W", XX, YY)
    D_v = eco.sample_vec("duff_D", XX, YY)
    L_v = eco.sample_vec("ground_light", XX, YY)
    R_v = eco.sample_vec("rockiness_R", XX, YY)
    rip_v = eco.sample_vec("cov_riparian", XX, YY)
    moss_v = eco.sample_vec("cov_moss", XX, YY)
    grn_v = eco.sample_vec("cov_grass_green", XX, YY)
    gld_v = eco.sample_vec("cov_grass_gold", XX, YY)

    # Vectorized root-uplift lookup -> mossy dark humus cushions on uplifted tree root mounds!
    fx_u = np.clip((XX - terrain.x0) / (terrain.x1 - terrain.x0) * (terrain.nx - 1), 0.0, terrain.nx - 1.001).astype(np.int32)
    fy_u = np.clip((YY - terrain.y0) / (terrain.y1 - terrain.y0) * (terrain.ny - 1), 0.0, terrain.ny - 1.001).astype(np.int32)
    up_v = terrain.grid_uplift[fy_u, fx_u]

    # Photographic Yosemite soil & groundcover palette matching forest_gallery_v16 (earthy golden duff & muted sage — ZERO neon green!)
    c_moss = np.array([0.042, 0.066, 0.024], np.float32)       # Muted woodland moss & clover
    c_rip_grn = np.array([0.056, 0.074, 0.032], np.float32)    # Earthy damp riparian loam & sedge earth (no Astroturf stripe!)
    c_meadow_grn = np.array([0.078, 0.092, 0.038], np.float32) # Muted Sierra sage-meadow turf
    c_meadow_gld = np.array([0.238, 0.178, 0.086], np.float32) # Sun-baked golden Sierra meadow straw & granite soil
    c_duff = np.array([0.145, 0.074, 0.030], np.float32)       # Toasted cinnamon Ponderosa pine-needle duff
    c_humus = np.array([0.048, 0.034, 0.018], np.float32)      # Rich dark shaded woodland humus (deep Cycles forest shadows!)
    c_granite_soil = np.array([0.215, 0.198, 0.172], np.float32)
    c_trail = np.array([0.242, 0.192, 0.136], np.float32)
    c_rut = np.array([0.128, 0.096, 0.064], np.float32)
    c_wet_gravel = np.array([0.340, 0.305, 0.258], np.float32)  # Damp Yosemite granite shore (multiplies fl_alb ~0.37 -> ~0.12 lin!)
    c_bed_sand = np.array([0.820, 0.740, 0.600], np.float32)    # Sunlit Sierran granite river sandbar (~0.28 lin!)
    c_bed_shingle = np.array([0.560, 0.505, 0.425], np.float32) # Sunlit river granite shingle & gravel (~0.19 lin!)

    gold_ratio = np.clip(gld_v / np.maximum(grn_v + gld_v + 0.05, 0.05), 0.0, 1.0)
    col = c_meadow_grn * (1.0 - gold_ratio[..., None]) + c_meadow_gld * gold_ratio[..., None]

    # Shaded woodland humus & accumulated pine-needle duff strictly from simulated D_v & L_v!
    shade_w = np.clip((0.76 - L_v) / 0.56, 0.0, 1.0)
    col = col * (1.0 - shade_w[..., None] * 0.72) + c_humus * (shade_w[..., None] * 0.72)
    duff_w = np.clip(D_v * 1.45, 0.0, 0.85)
    col = col * (1.0 - duff_w[..., None]) + c_duff * duff_w[..., None]

    # Emergent velvet emerald moss on moist shaded forest floor & uplifted tree root mounds!
    m_w = np.clip(moss_v * 1.15 + np.clip(up_v * 2.2, 0.0, 0.55) * np.clip(W_v - 0.30, 0.0, 1.0), 0.0, 0.85)
    col = col * (1.0 - m_w[..., None]) + c_moss * m_w[..., None]

    # Exposed granite gravel on steep rocky patches (R_v) + rich sage/chaparral/pine slope carpeting on distant Yosemite hillside (y > 38m)!
    rk_w = np.clip((R_v - 0.52) * 1.15, 0.0, 0.58)
    col = col * (1.0 - rk_w[..., None]) + c_granite_soil * rk_w[..., None]
    hill_w = np.clip((YY - 34.0) / 30.0, 0.0, 1.0)
    chap_n = 0.5 + 0.5 * np.sin(XX * 0.14 + YY * 0.11) * np.cos(XX * 0.27 - YY * 0.19)
    c_chaparral = np.array([0.032, 0.048, 0.022], np.float32) * (0.72 + 0.56 * chap_n[..., None])
    c_talus = np.array([0.135, 0.130, 0.122], np.float32)
    talus_mask = np.clip((np.sin(XX * 0.09 - YY * 0.07) * np.cos(XX * 0.19 + YY * 0.13) - 0.38) * 2.2, 0.0, 1.0) * hill_w
    col = col * (1.0 - hill_w[..., None] * 0.85) + c_chaparral * (hill_w[..., None] * 0.85)
    col = col * (1.0 - talus_mask[..., None] * 0.55) + c_talus * (talus_mask[..., None] * 0.55)

    # Lush emerald riparian green zone hugging BOTH creek banks + dark wet shoreline & river shingle bed!
    CY_v = creek_center_y_vec(XX)
    HW_v = creek_half_width_vec(XX)
    DC_v = np.abs(YY - CY_v)
    WZ_v = creek_water_height_vec(XX)
    above_w = ZZ - WZ_v  # <0 underwater, 0..0.22 wet dark shoreline, 0.22..1.2 lush emerald riparian terrace!

    rip_w = np.clip(rip_v * 1.25 * np.exp(-((np.maximum(0.0, DC_v - HW_v * 0.92) / 4.2) ** 1.5)), 0.0, 0.90)
    col = col * (1.0 - rip_w[..., None]) + c_rip_grn * rip_w[..., None]

    # Wet darkened capillary shoreline band (0..0.24m above waterline) -> natural damp granite bank!
    wet_rim = np.exp(-(((np.clip(above_w, -0.10, 0.36) - 0.04) / 0.14) ** 2)) * (DC_v < HW_v * 1.7)
    col = col * (1.0 - 0.65 * wet_rim[..., None]) + c_wet_gravel * (0.65 * wet_rim[..., None])

    # Sunlit varied Sierra granite sand & river shingle streambed (crystal-clear refraction underneath Yosemite snowmelt!)
    bed_var = 0.5 + 0.5 * np.sin(XX * 0.48 + YY * 0.62) * np.cos(XX * 1.15 - YY * 0.85)
    c_bed_map = c_bed_shingle[None, None, :] * (1.0 - bed_var[..., None]) + c_bed_sand[None, None, :] * bed_var[..., None]
    sub_w = np.clip((-above_w) / 0.14, 0.0, 1.0) * (DC_v < HW_v * 1.45)
    col = col * (1.0 - 0.90 * sub_w[..., None]) + c_bed_map * (0.90 * sub_w[..., None])

    # Winding backcountry dirt two-track (strictly outside submerged creek!)
    tx_v = np.vectorize(trail_center_x)(YY).astype(np.float32)
    dt_v = np.abs(XX - tx_v)
    edge_wob = 0.38 * np.sin(YY * 0.42 + XX * 0.25) + 0.22 * np.cos(YY * 1.15 - XX * 0.55)
    in_tr = (dt_v < 3.2) & (YY >= -42.0) & (YY <= 82.0) & (DC_v > HW_v * 1.15)
    tw = np.where(in_tr, np.exp(-((np.maximum(0.0, dt_v - 0.10 + edge_wob * 0.32) / 1.55) ** 2.4)), 0.0)
    rut_w = np.exp(-(((np.abs(dt_v - 0.78)) / 0.34) ** 2))
    ctr_g = np.exp(-((dt_v / 0.46) ** 2)) * 0.55
    road_c = c_trail * (1.0 - 0.50 * rut_w[..., None]) + c_rut * (0.50 * rut_w[..., None])
    road_c = road_c * (1.0 - 0.55 * ctr_g[..., None]) + col * (0.55 * ctr_g[..., None])
    col = col * (1.0 - 0.82 * tw[..., None]) + road_c * (0.82 * tw[..., None])

    P = np.stack([XX, ZZ, -YY], axis=-1).reshape(-1, 3).astype(np.float32)
    U = np.stack([XX * 0.60, YY * 0.60], axis=-1).reshape(-1, 2).astype(np.float32)
    C = np.ones((len(P), 4), dtype=np.float32)
    C[:, :3] = np.clip(col.reshape(-1, 3), 0.012, 0.78)
    jj, ii = np.meshgrid(np.arange(NY, dtype=np.uint32), np.arange(NX, dtype=np.uint32), indexing="ij")
    s = NX + 1
    I = np.stack([
        (jj * s + ii).ravel(), (jj * s + ii + 1).ravel(), ((jj + 1) * s + ii + 1).ravel(),
        (jj * s + ii).ravel(), ((jj + 1) * s + ii + 1).ravel(), ((jj + 1) * s + ii).ravel(),
    ], axis=-1).ravel()
    N = compute_smooth_normals(P, I)
    mb_floor.add_chunk(P, N, U, I, C)

    # 2) SCULPTED ROCKY MOUNTAIN STREAM BOULDERS, MOSSY BANK ROCKS & RIVER COBBLES (ZERO FLAT PANCAKES!)
    rng_s = np.random.default_rng(6118)
    emergent_boulders: list[tuple[float, float, float]] = []

    def add_faceted_rock(
        cx: float, cy: float, cz: float, rx: float, ry: float, rz: float,
        moss_amt: float, wet_dark: float, is_cobble: bool = False,
    ) -> None:
        # Smooth water-sculpted Sierra river granite boulder OR tumbled river cobble (zero PS2 flat facets!)
        n_lat = 6 if is_cobble else 9
        n_lon = 10 if is_cobble else 14
        planes = []
        if not is_cobble:
            for _ in range(8):
                pd = rng_s.normal(0.0, 1.0, 3).astype(np.float32)
                pd /= max(float(np.linalg.norm(pd)), 1e-6)
                planes.append((pd, float(rng_s.uniform(0.66, 0.94))))
        yaw_r = float(rng_s.uniform(0.0, 6.283))
        cy_r, sy_r = math.cos(yaw_r), math.sin(yaw_r)
        ph0 = float(rng_s.uniform(0.0, 6.283))

        verts = []
        for la in range(n_lat + 1):
            th = la * math.pi / n_lat
            st, ct = math.sin(th), math.cos(th)
            for lo in range(n_lon):
                ph = lo * (2.0 * math.pi / n_lon)
                ux, uy, uz = st * math.cos(ph), st * math.sin(ph), ct
                if is_cobble:
                    rad_s = 1.0 + 0.08 * math.sin(ph * 2.0 + th * 3.0 + ph0)
                    px, py, pz = ux * rx * rad_s, uy * ry * rad_s, uz * rz * rad_s
                else:
                    pt = np.array([ux, uy, uz], np.float32)
                    for pd, dmax in planes:
                        proj = float(np.dot(pt, pd))
                        if proj > dmax:
                            # Soft water-rounded bevel instead of razor-flat low-poly slice
                            pt -= pd * (proj - dmax) * 0.62
                    bump = 1.0 + 0.07 * math.sin(ph * 3.0 + ph0) * math.sin(th * 2.0) + 0.04 * math.cos(ph * 5.0 - th * 4.0)
                    px, py, pz = float(pt[0]) * rx * bump, float(pt[1]) * ry * bump, float(pt[2]) * rz * bump
                wx = cx + px * cy_r - py * sy_r
                wy = cy + px * sy_r + py * cy_r
                wz = cz + pz
                verts.append([wx, wy, wz])
        V = np.asarray(verts, np.float32)
        tris = []
        for la in range(n_lat):
            for lo in range(n_lon):
                ln = (lo + 1) % n_lon
                a, b = la * n_lon + lo, la * n_lon + ln
                c, d = (la + 1) * n_lon + lo, (la + 1) * n_lon + ln
                if la > 0:
                    tris.append([a, d, b])
                if la < n_lat - 1:
                    tris.append([a, c, d])
        T = np.asarray(tris, np.uint32)
        P_y = sim_to_yup(V)
        I_r = T.ravel()
        N_y = compute_smooth_normals(P_y, I_r)

        # Clean isometric UV projection (top-down XZ for horizontal crowns + side projection -> zero stretched bands!)
        is_top = np.abs(N_y[:, 1]) > 0.55
        u_top = P_y[:, 0] * 0.85
        v_top = P_y[:, 2] * 0.85
        u_side = (P_y[:, 0] + P_y[:, 2]) * 0.65
        v_side = P_y[:, 1] * 0.85
        U_r = np.stack([np.where(is_top, u_top, u_side), np.where(is_top, v_top, v_side)], axis=-1).astype(np.float32)
        up_f = np.clip((N_y[:, 1] - 0.32) / 0.55, 0.0, 1.0) ** 1.4
        # Realistic darkened capillary wet-rock splash collar (keep submerged river pebbles sunlit & readable through clear water!)
        wz_loc = creek_water_height_sim(cx)
        splash_wet = np.clip(1.0 - np.maximum(0.0, P_y[:, 1] - wz_loc) / 0.34, 0.0, 1.0) * wet_dark
        if is_cobble:
            # Varied light Yosemite granite, warm golden quartz & pale river-tan tumbled cobbles!
            tone_r = float(rng_s.uniform(0.76, 1.24))
            warm_k = float(rng_s.uniform(-0.08, 0.12))
            shade = tone_r * (1.0 - 0.24 * splash_wet)
            C_r = np.ones((len(P_y), 4), dtype=np.float32)
            m_cap = np.clip(moss_amt * up_f * (1.0 - 0.85 * np.clip(wz_loc - P_y[:, 1] + 0.06, 0.0, 1.0)), 0.0, 0.65)
            C_r[:, 0] = np.clip((0.86 + warm_k) * shade * (1.0 - m_cap) + 0.075 * m_cap, 0.12, 0.98)
            C_r[:, 1] = np.clip((0.82 + warm_k * 0.4) * shade * (1.0 - m_cap) + 0.155 * m_cap, 0.12, 0.96)
            C_r[:, 2] = np.clip((0.76 - warm_k * 0.6) * shade * (1.0 - m_cap) + 0.038 * m_cap, 0.10, 0.94)
        else:
            shade = float(rng_s.uniform(0.74, 1.16)) * (1.0 - 0.44 * splash_wet)
            C_r = np.ones((len(P_y), 4), dtype=np.float32)
            m_cap = np.clip(moss_amt * up_f * (1.0 - 0.72 * np.clip(wz_loc - P_y[:, 1] + 0.08, 0.0, 1.0)), 0.0, 0.86)
            C_r[:, 0] = (0.80 * shade) * (1.0 - m_cap) + 0.065 * m_cap
            C_r[:, 1] = (0.78 * shade) * (1.0 - m_cap) + 0.145 * m_cap
            C_r[:, 2] = (0.75 * shade) * (1.0 - m_cap) + 0.032 * m_cap
        # Small river cobbles go into MicroMid/RiverCobbles (pass-through wading + 68m HW cull); big boulders stay solid in tiled SierraBoulders!
        (grid_cobbles if is_cobble else grid_rocks).get(cx, cy).add_chunk(P_y, N_y, U_r, I_r, C_r)

    bx_br = trail_center_x(-15.0)
    # A) 240 rugged mossy bank boulders armoring BOTH rocky banks of the alpine creek!
    for _ in range(240):
        x = float(rng_s.uniform(-44.0, 44.0))
        if abs(x - bx_br) < 3.0:
            continue
        cy, hw = creek_center_y(x), creek_half_width(x)
        side = float(rng_s.choice([-1.0, 1.0]))
        y = cy + side * hw * float(rng_s.uniform(0.84, 1.38))
        gz = terrain.sample(x, y)
        wz = creek_water_height_sim(x)
        rad = float(rng_s.uniform(0.24, 0.92))
        moss_a = float(np.clip(eco.sample("cov_moss", x, y) * 1.4 + 0.32, 0.25, 0.92))
        wet_d = 1.0 if (gz - wz) < 0.24 else 0.35
        add_faceted_rock(x, y, gz - rad * 0.26, rad * rng_s.uniform(0.9, 1.4), rad * rng_s.uniform(0.75, 1.2), rad * rng_s.uniform(0.55, 0.85), moss_a, wet_d, is_cobble=False)

    # B) 1,050 stream-worn submerged sunlit granite cobbles + 42 emergent mid-stream mossy rapids boulders!
    for idx_c in range(1092):
        # Concentrate dense colorful river pebbles along the scenic waterfall + bridge corridor (-24..+18m)!
        x = float(rng_s.uniform(-24.0, 18.0)) if (idx_c >= 42 and idx_c < 620) else float(rng_s.uniform(-42.0, 42.0))
        cy, hw = creek_center_y(x), creek_half_width(x)
        y = cy + float(rng_s.uniform(-hw * 0.88, hw * 0.88))
        gz = terrain.sample(x, y)
        wz = creek_water_height_sim(x)
        if idx_c < 42 and abs(x - bx_br) > 3.2:
            rad = float(rng_s.uniform(0.32, 0.72))
            bz_r = wz - rad * 0.28
            add_faceted_rock(x, y, bz_r, rad * 1.25, rad * 1.0, rad * 0.82, moss_amt=0.72, wet_dark=0.62, is_cobble=False)
            emergent_boulders.append((x, y, rad * 1.15))
        else:
            rad = float(rng_s.uniform(0.07, 0.26))
            add_faceted_rock(x, y, gz + rad * 0.14, rad * rng_s.uniform(1.0, 1.45), rad * rng_s.uniform(0.8, 1.2), rad * rng_s.uniform(0.38, 0.62), moss_amt=0.10, wet_dark=0.25, is_cobble=True)

    # B2) UPSTREAM TIERED GRANITE WATERFALL LEDGE BOULDERS (x ~ -19.5 .. -13.0 m — pure clear cascading stream, ZERO opaque white planes!)
    for wl_i in range(28):
        wx_l = float(rng_s.uniform(-19.5, -13.0))
        cy_l, hw_l = creek_center_y(wx_l), creek_half_width(wx_l)
        wy_l = cy_l + float(rng_s.uniform(-hw_l * 1.18, hw_l * 1.18))
        gz_l = terrain.sample(wx_l, wy_l)
        rad_l = float(rng_s.uniform(0.45, 1.15))
        add_faceted_rock(wx_l, wy_l, gz_l - rad_l * 0.18, rad_l * 1.3, rad_l * 1.1, rad_l * 0.78, moss_amt=0.80, wet_dark=0.78, is_cobble=False)

    # B3) 4 MOSSY WEATHERED CREEK LOG JAMS WEDGED NATURALLY ACROSS STREAM BOULDERS!
    for jx, jyaw, jlen, jrad in [(-24.5, 1.15, 5.8, 0.22), (-10.8, 1.92, 5.2, 0.20), (14.2, 1.28, 6.0, 0.24), (27.0, 1.85, 5.5, 0.21)]:
        jcy = creek_center_y(jx)
        dx_j, dy_j = math.cos(jyaw), math.sin(jyaw)
        px_j, py_j = -dy_j, dx_j
        ns_j, nr_j = 12, 10
        angs_j = np.linspace(0.0, 2.0 * math.pi, nr_j + 1, dtype=np.float32)
        Vj = np.zeros((ns_j, nr_j + 1, 3), np.float32); UVj = np.zeros((ns_j, nr_j + 1, 2), np.float32)
        for si in range(ns_j):
            sf = si / float(ns_j - 1); sm = (sf - 0.5) * jlen
            cx_j, cy_j = jx + dx_j * sm, jcy + dy_j * sm
            r_j = jrad * (1.12 - 0.35 * sf)
            cz_j = max(terrain.sample(cx_j, cy_j) + r_j * 0.35, creek_water_height_sim(cx_j) + 0.08 + 0.22 * math.sin(sf * math.pi))
            Vj[si, :, 0] = cx_j + px_j * np.cos(angs_j) * r_j
            Vj[si, :, 1] = cy_j + py_j * np.cos(angs_j) * r_j
            Vj[si, :, 2] = cz_j + np.sin(angs_j) * r_j
            UVj[si, :, 0] = np.linspace(0.0, 1.0, nr_j + 1); UVj[si, :, 1] = sf * 2.5
        Pj = sim_to_yup(Vj.reshape(-1, 3)); st_j = nr_j + 1
        ii_j, jj_j = np.meshgrid(np.arange(ns_j - 1, dtype=np.uint32), np.arange(nr_j, dtype=np.uint32), indexing="ij")
        Ij = np.stack([ii_j * st_j + jj_j, ii_j * st_j + jj_j + 1, (ii_j + 1) * st_j + jj_j + 1, ii_j * st_j + jj_j, (ii_j + 1) * st_j + jj_j + 1, (ii_j + 1) * st_j + jj_j], axis=-1).ravel()
        Nj = compute_smooth_normals(Pj, Ij)
        up_j = (np.clip(Nj[:, 1], 0.0, 1.0) ** 1.2) * 0.85
        Cj = np.ones((len(Pj), 4), np.float32)
        Cj[:, 0] = 0.58 * (1.0 - up_j) + 0.052 * up_j
        Cj[:, 1] = 0.54 * (1.0 - up_j) + 0.148 * up_j
        Cj[:, 2] = 0.48 * (1.0 - up_j) + 0.028 * up_j
        mb_log.add_chunk(Pj, Nj, UVj.reshape(-1, 2), Ij, Cj)

    # 3) HIGH-RES SILKY-SMOOTH CRYSTAL-CLEAR ALPINE STREAM SURFACE (zero Nyquist vertex zig-zags -> smooth animated shader ripples!)
    WX, WY = 340, 22
    wxs = np.linspace(-88.0, 88.0, WX + 1, dtype=np.float32)
    vs_w = np.linspace(-1.0, 1.0, WY + 1, dtype=np.float32)
    Pw = np.zeros(((WY + 1) * (WX + 1), 3), dtype=np.float32)
    Uw = np.zeros(((WY + 1) * (WX + 1), 2), dtype=np.float32)
    idx_w = 0
    for vf in vs_w:
        vff = float(vf)
        for xf in wxs:
            xff = float(xf)
            cy = creek_center_y(xff)
            hw = creek_half_width(xff) * 1.18  # Tucks cleanly into rocky banks -> ZERO floating edge seam!
            wy = cy + vff * hw
            wz = creek_water_height_sim(xff)
            # Gentle long-wavelength hydraulic swell only (dx=0.52m, wavelength ~6m -> 100% smooth normals!)
            swell = (0.0038 * math.sin(xff * 0.95 + vff * 1.6) + 0.0022 * math.cos(xff * 1.55 - vff * 2.1)) * (1.0 - 0.78 * vff * vff)
            Pw[idx_w] = (xff, wz + swell, -wy)
            Uw[idx_w] = (xff * 0.25, vff * 1.0)
            idx_w += 1
    jj, ii = np.meshgrid(np.arange(WY, dtype=np.uint32), np.arange(WX, dtype=np.uint32), indexing="ij")
    sw = WX + 1
    Iw = np.stack([
        (jj * sw + ii).ravel(), (jj * sw + ii + 1).ravel(), ((jj + 1) * sw + ii + 1).ravel(),
        (jj * sw + ii).ravel(), ((jj + 1) * sw + ii + 1).ravel(), ((jj + 1) * sw + ii).ravel(),
    ], axis=-1).ravel()
    Nw = compute_smooth_normals(Pw, Iw)
    mb_water.add_chunk(Pw, Nw, Uw, Iw)

    # Whitewater foam rings removed (opaque alpha-blend collars read like paper cutouts; crisp riffled water normals handle rapids cleanly!)

    # 4) CONTINUOUS SWEPT-ARCH YOSEMITE CEDAR TIMBER BRIDGE (anchored cleanly onto exact uplifted terrain!)
    bx = trail_center_x(-15.0)
    by = creek_center_y(bx)
    dx_t = trail_center_x(by + 3.0) - trail_center_x(by - 3.0)
    dy_t = 6.0
    tl = math.hypot(dx_t, dy_t)
    fwd = np.array([dx_t / tl, dy_t / tl], dtype=np.float32)
    rgt = np.array([fwd[1], -fwd[0]], dtype=np.float32)
    bridge_len = 8.6
    bridge_w = 4.6
    z_start = terrain.sample(bx - fwd[0] * (bridge_len * 0.5), by - fwd[1] * (bridge_len * 0.5))
    z_end = terrain.sample(bx + fwd[0] * (bridge_len * 0.5), by + fwd[1] * (bridge_len * 0.5))
    z_crown = max(z_start, z_end, creek_water_height_sim(bx) + 0.44) + 0.18

    def bridge_z(sf: float) -> float:
        return z_start * (1.0 - sf) + z_end * sf + (z_crown - 0.5 * (z_start + z_end)) * (math.sin(sf * math.pi) ** 1.15)

    def bridge_pitch(sf: float) -> float:
        eps = 0.015
        return math.atan2(bridge_z(min(1.0, sf + eps)) - bridge_z(max(0.0, sf - eps)), max((min(1.0, sf + eps) - max(0.0, sf - eps)) * bridge_len, 1e-4))

    def add_oriented_box(mb: MeshBuilder, c_sim: np.ndarray, half: np.ndarray, col_rgb: np.ndarray, uv_scale: float = 0.6, pitch_rad: float = 0.0):
        sx, sy, sz = float(half[0]), float(half[1]), float(half[2])
        cp, sp_r = math.cos(pitch_rad), math.sin(pitch_rad)
        ax_x = np.array([rgt[0], rgt[1], 0.0], np.float32)
        ax_y = np.array([fwd[0] * cp, fwd[1] * cp, sp_r], np.float32)
        ax_z = np.array([-fwd[0] * sp_r, -fwd[1] * sp_r, cp], np.float32)
        faces = [(ax_z, sz, ax_x, sx, ax_y, sy), (-ax_z, sz, ax_x, sx, -ax_y, sy), (ax_x, sx, ax_y, sy, ax_z, sz), (-ax_x, sx, -ax_y, sy, ax_z, sz), (ax_y, sy, -ax_x, sx, ax_z, sz), (-ax_y, sy, ax_x, sx, ax_z, sz)]
        bp, bn, bu, bi = [], [], [], []
        vc = 0
        for n_dir, d_n, u_dir, d_u, v_dir, d_v in faces:
            fc = c_sim + n_dir * d_n
            bp.extend([fc - u_dir * d_u - v_dir * d_v, fc + u_dir * d_u - v_dir * d_v, fc + u_dir * d_u + v_dir * d_v, fc - u_dir * d_u + v_dir * d_v])
            bn.extend([n_dir] * 4)
            bu.extend([[0, 0], [d_u * 2 * uv_scale, 0], [d_u * 2 * uv_scale, d_v * 2 * uv_scale], [0, d_v * 2 * uv_scale]])
            bi.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3])
            vc += 4
        mb.add_chunk(sim_to_yup(np.array(bp, np.float32)), sim_to_yup(np.array(bn, np.float32)), np.array(bu, np.float32), np.array(bi, np.uint32), np.tile(np.array([col_rgb[0], col_rgb[1], col_rgb[2], 1.0], np.float32), (len(bp), 1)))

    def add_swept_arch_beam(mb: MeshBuilder, x_off: float, z_off: float, half_w: float, half_h: float, sf0: float, sf1: float, n_seg: int, col_rgb: np.ndarray, uv_along: float = 0.45):
        sfs = np.linspace(sf0, sf1, n_seg + 1, dtype=np.float32)
        ax_x = np.array([rgt[0], rgt[1], 0.0], np.float32)
        rings = np.zeros((n_seg + 1, 4, 3), np.float32)
        s_len = np.zeros(n_seg + 1, np.float32)
        for i, sf_v in enumerate(sfs):
            sf = float(sf_v); sm = (sf - 0.5) * bridge_len
            p_rad = bridge_pitch(sf); cp, sp_r = math.cos(p_rad), math.sin(p_rad)
            ax_z = np.array([-fwd[0] * sp_r, -fwd[1] * sp_r, cp], np.float32)
            ctr = np.array([bx + fwd[0] * sm + rgt[0] * x_off, by + fwd[1] * sm + rgt[1] * x_off, bridge_z(sf) + z_off], np.float32)
            rings[i] = [ctr - ax_x * half_w - ax_z * half_h, ctr + ax_x * half_w - ax_z * half_h, ctr + ax_x * half_w + ax_z * half_h, ctr - ax_x * half_w + ax_z * half_h]
            if i > 0:
                s_len[i] = s_len[i - 1] + float(np.linalg.norm(rings[i, 0] - rings[i - 1, 0]))
        bp, bn, bu, bi = [], [], [], []
        vc = 0
        for c0, c1, face_w in [(0, 1, half_w * 2.0), (1, 2, half_h * 2.0), (2, 3, half_w * 2.0), (3, 0, half_h * 2.0)]:
            for i in range(n_seg):
                v0, v1, v2, v3 = rings[i, c0], rings[i, c1], rings[i + 1, c1], rings[i + 1, c0]
                fn = np.cross(v1 - v0, v2 - v0); fn /= max(float(np.linalg.norm(fn)), 1e-6)
                if float(np.dot(fn, (v0 + v1) * 0.5 - 0.25 * rings[i].sum(axis=0))) < 0.0:
                    fn = -fn; bp.extend([v0, v3, v2, v1])
                    bu.extend([[0.0, s_len[i] * uv_along], [0.0, s_len[i + 1] * uv_along], [face_w * uv_along, s_len[i + 1] * uv_along], [face_w * uv_along, s_len[i] * uv_along]])
                else:
                    bp.extend([v0, v1, v2, v3])
                    bu.extend([[0.0, s_len[i] * uv_along], [face_w * uv_along, s_len[i] * uv_along], [face_w * uv_along, s_len[i + 1] * uv_along], [0.0, s_len[i + 1] * uv_along]])
                bn.extend([fn] * 4); bi.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3]); vc += 4
        for end_i, flip in ((0, True), (n_seg, False)):
            r_end = rings[end_i]
            pts_c = [r_end[0], r_end[3], r_end[2], r_end[1]] if flip else [r_end[0], r_end[1], r_end[2], r_end[3]]
            fn = np.cross(pts_c[1] - pts_c[0], pts_c[2] - pts_c[0]); fn /= max(float(np.linalg.norm(fn)), 1e-6)
            bp.extend(pts_c); bn.extend([fn] * 4); bu.extend([[0, 0], [0.25, 0], [0.25, 0.25], [0, 0.25]]); bi.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3]); vc += 4
        mb.add_chunk(sim_to_yup(np.array(bp, np.float32)), sim_to_yup(np.array(bn, np.float32)), np.array(bu, np.float32), np.array(bi, np.uint32), np.tile(np.array([col_rgb[0], col_rgb[1], col_rgb[2], 1.0], np.float32), (len(bp), 1)))

    rng_br = np.random.default_rng(5519)
    n_planks = 36
    plank_l = bridge_len / n_planks
    for pi in range(n_planks):
        sf = (pi + 0.5) / n_planks; sm = (sf - 0.5) * bridge_len
        tint = float(rng_br.uniform(0.86, 1.14))
        add_oriented_box(mb_bridge_deck, np.array([bx + fwd[0] * sm, by + fwd[1] * sm, bridge_z(sf) - 0.052], np.float32), np.array([bridge_w * 0.5 - 0.16, plank_l * 0.455, 0.056], np.float32), np.array([1.02 * tint, 0.96 * tint, 0.88 * tint], np.float32), uv_scale=0.45, pitch_rad=bridge_pitch(sf))

    for sx_off in (-1.92, -0.66, 0.66, 1.92):
        ns_l, nr_l = 20, 12
        angs = np.linspace(0, 2 * math.pi, nr_l + 1, dtype=np.float32)
        V = np.zeros((ns_l, nr_l + 1, 3), np.float32); UV = np.zeros((ns_l, nr_l + 1, 2), np.float32)
        for si in range(ns_l):
            sf = si / float(ns_l - 1); sm = (sf - 0.5) * (bridge_len + 0.5)
            cx_l, cy_l, cz_l = bx + fwd[0] * sm + rgt[0] * sx_off, by + fwd[1] * sm + rgt[1] * sx_off, bridge_z(sf) - 0.27
            V[si, :, 0] = cx_l + rgt[0] * np.cos(angs) * 0.19; V[si, :, 1] = cy_l + rgt[1] * np.cos(angs) * 0.19; V[si, :, 2] = cz_l + np.sin(angs) * 0.19
            UV[si, :, 0] = np.linspace(0, 1.0, nr_l + 1); UV[si, :, 1] = sf * 3.5
        Pl = sim_to_yup(V.reshape(-1, 3)); st = nr_l + 1
        ii_l, jj_l = np.meshgrid(np.arange(ns_l - 1, dtype=np.uint32), np.arange(nr_l, dtype=np.uint32), indexing="ij")
        Il = np.stack([ii_l * st + jj_l, ii_l * st + jj_l + 1, (ii_l + 1) * st + jj_l + 1, ii_l * st + jj_l, (ii_l + 1) * st + jj_l + 1, (ii_l + 1) * st + jj_l], axis=-1).ravel()
        mb_bridge_logs.add_chunk(Pl, compute_smooth_normals(Pl, Il), UV.reshape(-1, 2), Il)

    for side in (-1.0, 1.0):
        rail_x = side * (bridge_w * 0.5 - 0.14)
        add_swept_arch_beam(mb_bridge_deck, rail_x, 0.01, 0.115, 0.125, 0.0, 1.0, 24, np.array([0.88, 0.82, 0.74], np.float32))
        add_swept_arch_beam(mb_bridge_deck, rail_x, 0.48, 0.048, 0.044, 0.035, 0.965, 24, np.array([0.96, 0.90, 0.82], np.float32))
        add_swept_arch_beam(mb_bridge_deck, rail_x, 0.88, 0.078, 0.052, 0.025, 0.975, 24, np.array([1.05, 0.98, 0.90], np.float32))
        for post_sf in (0.04, 0.27, 0.50, 0.73, 0.96):
            sm = (post_sf - 0.5) * bridge_len
            cx_p, cy_p, bz_p = bx + fwd[0] * sm + rgt[0] * rail_x, by + fwd[1] * sm + rgt[1] * rail_x, bridge_z(post_sf)
            add_oriented_box(mb_bridge_deck, np.array([cx_p, cy_p, bz_p + 0.32], np.float32), np.array([0.088, 0.088, 0.58], np.float32), np.array([0.84, 0.78, 0.70], np.float32), uv_scale=0.55)
            add_oriented_box(mb_bridge_deck, np.array([cx_p, cy_p, bz_p + 0.945], np.float32), np.array([0.108, 0.108, 0.024], np.float32), np.array([0.95, 0.88, 0.80], np.float32), uv_scale=0.55)

    for end_sf in (0.0, 1.0):
        sm = (end_sf - 0.5) * (bridge_len + 0.12)
        add_oriented_box(mb_peaks, np.array([bx + fwd[0] * sm, by + fwd[1] * sm, bridge_z(end_sf) - 0.34], np.float32), np.array([bridge_w * 0.54, 0.36, 0.34], np.float32), np.array([0.28, 0.27, 0.25], np.float32), uv_scale=0.5)

    # 5) GENTLE NATURAL FORESTED SIERRA FOOTHILL RIDGELINE (exact forest_gallery_v16 / Cycles horizon!)
    #    Eliminates the giant blurry grey Play-Doh pyramid wall so silhouetted Ponderosa crowns shine against clean sky!
    MX, MY = 200, 100
    rng_m = np.random.default_rng(9412)
    UU, VV = np.meshgrid(np.linspace(0.0, 1.0, MX + 1, dtype=np.float32), np.linspace(0.0, 1.0, MY + 1, dtype=np.float32))
    h = np.zeros((MY + 1, MX + 1), dtype=np.float32)
    amp = 1.0
    for oct_i, (fx_m, fy_m) in enumerate([(3, 2), (7, 4), (15, 8), (31, 16), (63, 32)]):
        g = rng_m.uniform(-1.0, 1.0, size=(fy_m + 2, fx_m + 2)).astype(np.float32)
        gx, gy = UU * fx_m, VV * fy_m
        ix, iy = np.clip(gx.astype(np.int32), 0, fx_m), np.clip(gy.astype(np.int32), 0, fy_m)
        tx, ty = gx - ix, gy - iy
        sx, sy = tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty)
        val = (1 - sx) * (1 - sy) * g[iy, ix] + sx * (1 - sy) * g[iy, ix + 1] + (1 - sx) * sy * g[iy + 1, ix] + sx * sy * g[iy + 1, ix + 1]
        h += amp * ((0.55 + 0.45 * val) if oct_i == 0 else (1.0 - np.abs(val)) ** 1.38)
        amp *= 0.48
    h = (h - h.min()) / max(float(h.max() - h.min()), 1e-5)
    Pm = np.zeros(((MY + 1) * (MX + 1), 3), dtype=np.float32)
    Um = np.zeros(((MY + 1) * (MX + 1), 2), dtype=np.float32)
    Cm = np.ones(((MY + 1) * (MX + 1), 4), dtype=np.float32)
    idx_v = 0
    for j in range(MY + 1):
        vf = j / float(MY); y_m = 240.0 + vf * 350.0; env_y = math.sin(vf * math.pi) ** 0.85
        for i in range(MX + 1):
            uf = i / float(MX); x_m = -560.0 + uf * 1120.0
            massif = 0.42 + 0.18 * math.exp(-((uf - 0.30) / 0.25) ** 2) + 0.14 * math.exp(-((uf - 0.72) / 0.24) ** 2)
            Pm[idx_v] = (x_m, 10.0 + env_y * massif * (40.0 * float(h[j, i]) + 15.0), -y_m)
            Um[idx_v] = (uf * 58.0, vf * 29.0); idx_v += 1
    jj, ii = np.meshgrid(np.arange(MY, dtype=np.uint32), np.arange(MX, dtype=np.uint32), indexing="ij")
    sm = MX + 1
    Im = np.stack([(jj * sm + ii).ravel(), (jj * sm + ii + 1).ravel(), ((jj + 1) * sm + ii + 1).ravel(), (jj * sm + ii).ravel(), ((jj + 1) * sm + ii + 1).ravel(), ((jj + 1) * sm + ii).ravel()], axis=-1).ravel()
    Nm = compute_smooth_normals(Pm, Im)
    elev_m, slope_up = Pm[:, 1], np.clip(Nm[:, 1], 0.0, 1.0)
    rock_m = np.clip((0.76 - slope_up) / 0.26, 0.0, 1.0) * np.clip((elev_m - 24.0) / 22.0, 0.0, 1.0)
    cliff_col = np.array([0.16, 0.175, 0.20], np.float32) * (1.0 - h.ravel()[:, None]) + np.array([0.34, 0.33, 0.32], np.float32) * h.ravel()[:, None]
    base_col = np.array([0.032, 0.056, 0.028], np.float32) * (1.0 - rock_m[:, None]) + cliff_col * rock_m[:, None]
    Cm[:, :3] = base_col
    mb_peaks.add_chunk(Pm, Nm, Um, Im, Cm)

    # 6) BACKCOUNTRY CAMP STORY PROPS (Weathered Canvas A-Frame Tent, Hewn Firewood Bench Logs & Glowing Brass Camp Lanterns!)
    # A) Hewn cedar campfire seating logs + firewood stack encircling the campfire (-1.5, -30.8)!
    for bx_c, by_c, byaw_c, blen_c, brad_c in [
        (-3.6, -32.2, 0.55, 2.2, 0.21), (0.9, -32.6, -0.45, 2.0, 0.20), (-3.8, -29.2, -0.85, 1.7, 0.18),
    ]:
        dx_b, dy_b = math.cos(byaw_c), math.sin(byaw_c)
        px_b, py_b = -dy_b, dx_b
        ns_b, nr_b = 6, 10
        angs_b = np.linspace(0.0, 2.0 * math.pi, nr_b + 1, dtype=np.float32)
        Vb = np.zeros((ns_b, nr_b + 1, 3), np.float32); UVb = np.zeros((ns_b, nr_b + 1, 2), np.float32)
        for si in range(ns_b):
            sf = si / float(ns_b - 1); sm = (sf - 0.5) * blen_c
            cx_b, cy_b = bx_c + dx_b * sm, by_c + dy_b * sm
            cz_b = terrain.sample(cx_b, cy_b) + brad_c * 0.78
            Vb[si, :, 0] = cx_b + px_b * np.cos(angs_b) * brad_c
            Vb[si, :, 1] = cy_b + py_b * np.cos(angs_b) * brad_c
            Vb[si, :, 2] = cz_b + np.sin(angs_b) * brad_c
            UVb[si, :, 0] = np.linspace(0.0, 1.0, nr_b + 1); UVb[si, :, 1] = sf * 2.0
        Pb = sim_to_yup(Vb.reshape(-1, 3)); stb = nr_b + 1
        ii_b, jj_b = np.meshgrid(np.arange(ns_b - 1, dtype=np.uint32), np.arange(nr_b, dtype=np.uint32), indexing="ij")
        Ib = np.stack([ii_b * stb + jj_b, ii_b * stb + jj_b + 1, (ii_b + 1) * stb + jj_b + 1, ii_b * stb + jj_b, (ii_b + 1) * stb + jj_b + 1, (ii_b + 1) * stb + jj_b], axis=-1).ravel()
        mb_bridge_logs.add_chunk(Pb, compute_smooth_normals(Pb, Ib), UVb.reshape(-1, 2), Ib)

    # B) Classic Weathered Olive-Canvas Backcountry A-Frame Tent tucked beside camp meadow (-8.6, -32.2)!
    tx_t, ty_t, tyaw_t = -8.6, -32.2, 0.42
    tz_t = terrain.sample(tx_t, ty_t)
    ct_y, st_y = math.cos(tyaw_t), math.sin(tyaw_t)
    tfwd = np.array([ct_y, st_y, 0.0], np.float32)
    trgt = np.array([-st_y, ct_y, 0.0], np.float32)
    tup = np.array([0.0, 0.0, 1.0], np.float32)
    t_c = np.array([tx_t, ty_t, tz_t], np.float32)
    tw_h, tl_h, th_h = 1.15, 1.48, 1.42
    fl = t_c + tfwd * tl_h - trgt * tw_h; fr = t_c + tfwd * tl_h + trgt * tw_h; ft = t_c + tfwd * tl_h + tup * th_h
    bl = t_c - tfwd * tl_h - trgt * tw_h; br = t_c - tfwd * tl_h + trgt * tw_h; bt = t_c - tfwd * tl_h + tup * th_h
    tent_v = sim_to_yup(np.array([fl, fr, ft, bl, br, bt], np.float32))
    tent_i = np.array([0, 2, 5, 0, 5, 3, 1, 4, 5, 1, 5, 2, 3, 5, 4], dtype=np.uint32)
    tent_col = np.tile(np.array([0.16, 0.21, 0.12, 1.0], np.float32), (6, 1))
    mb_tent.add_chunk(tent_v, compute_smooth_normals(tent_v, tent_i), np.zeros((6, 2), np.float32), tent_i, tent_col)

    # C) Two Warm Glowing Brass Camp Lanterns (one on camp bench stump, one perched on the south bridge rail post!)
    br_post_sm = (0.04 - 0.5) * bridge_len
    br_rail_x = -(bridge_w * 0.5 - 0.14)
    lantern_spots = [
        (bx + fwd[0] * br_post_sm + rgt[0] * br_rail_x, by + fwd[1] * br_post_sm + rgt[1] * br_rail_x, bridge_z(0.04) + 1.04),
        (-3.6, -32.2, terrain.sample(-3.6, -32.2) + 0.44),
    ]
    for lx_l, ly_l, lz_l in lantern_spots:
        n_l = 8
        lp, li_l = [], []
        angs_l = np.linspace(0.0, 2.0 * math.pi, n_l, endpoint=False, dtype=np.float32)
        for z_off, rad_l in ((-0.09, 0.055), (0.09, 0.055)):
            for a_l in angs_l:
                lp.append([lx_l + math.cos(a_l) * rad_l, ly_l + math.sin(a_l) * rad_l, lz_l + z_off])
        for k_l in range(n_l):
            kn_l = (k_l + 1) % n_l
            li_l.extend([k_l, kn_l, n_l + kn_l, k_l, n_l + kn_l, n_l + k_l])
        PL = sim_to_yup(np.asarray(lp, np.float32)); IL = np.asarray(li_l, np.uint32)
        CL = np.tile(np.array([1.0, 0.68, 0.24, 1.0], np.float32), (len(PL), 1))
        mb_lantern.add_chunk(PL, compute_smooth_normals(PL, IL), np.zeros((len(PL), 2), np.float32), IL, CL)

    # 7) X-RAY SUBSURFACE GEOLOGICAL STRATA: FRACTURED GRANITE BEDROCK + GLOWING GROUNDWATER AQUIFER!
    # Eliminates the empty slate void beneath the translucent soil cutaway when pressing [M]!
    BX, BY = 68, 60
    bxs = np.linspace(-62.0, 62.0, BX + 1, dtype=np.float32)
    bys = np.linspace(-42.0, 66.0, BY + 1, dtype=np.float32)
    BXX, BYY = np.meshgrid(bxs, bys)
    BZZ_surf = terrain.sample_vec(BXX, BYY)
    bed_z = BZZ_surf - (2.85 + 0.55 * np.sin(BXX * 0.14) * np.cos(BYY * 0.12) + 0.25 * np.sin(BXX * 0.35 + BYY * 0.28))
    P_bed = np.stack([BXX, bed_z, -BYY], axis=-1).reshape(-1, 3).astype(np.float32)
    U_bed = np.stack([BXX * 0.25, BYY * 0.25], axis=-1).reshape(-1, 2).astype(np.float32)
    # Subtle topographic contour bands on dark subterranean bedrock for clear 3D depth perception!
    contour = np.exp(-((np.abs((BZZ_surf * 2.0) - np.round(BZZ_surf * 2.0)) / 0.065) ** 2)).reshape(-1)
    C_bed = np.ones((len(P_bed), 4), dtype=np.float32)
    C_bed[:, 0] = 0.055 + 0.065 * contour
    C_bed[:, 1] = 0.068 + 0.115 * contour
    C_bed[:, 2] = 0.082 + 0.145 * contour
    jj_b, ii_b = np.meshgrid(np.arange(BY, dtype=np.uint32), np.arange(BX, dtype=np.uint32), indexing="ij")
    sb = BX + 1
    I_bed = np.stack([(jj_b * sb + ii_b).ravel(), (jj_b * sb + ii_b + 1).ravel(), ((jj_b + 1) * sb + ii_b + 1).ravel(),
                      (jj_b * sb + ii_b).ravel(), ((jj_b + 1) * sb + ii_b + 1).ravel(), ((jj_b + 1) * sb + ii_b).ravel()], axis=-1).ravel()
    mb_bedrock.add_chunk(P_bed, compute_smooth_normals(P_bed, I_bed), U_bed, I_bed, C_bed)

    # Subsurface cerulean groundwater aquifer sheet rising gently into the creek banks!
    W_sub = eco.sample_vec("soil_W", BXX, BYY)
    wt_z = BZZ_surf - (1.85 - 1.42 * np.clip((W_sub - 0.28) / 0.72, 0.0, 1.0))
    P_wt = np.stack([BXX, wt_z, -BYY], axis=-1).reshape(-1, 3).astype(np.float32)
    C_wt = np.tile(np.array([0.08, 0.42, 0.78, 1.0], np.float32), (len(P_wt), 1))
    mb_watertable.add_chunk(P_wt, compute_smooth_normals(P_wt, I_bed), U_bed, I_bed, C_wt)

    return emergent_boulders

