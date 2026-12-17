"""4-species Yosemite trunks/roots/mycelium, instanced botanical canopies, understory scatter & animated wildlife."""
from __future__ import annotations

import math

import numpy as np

from simulature.ecology import SP_PINE, SP_CEDAR, SP_OAK, SP_ALDER
from simulature.flora import build_botanical_bough_prototypes
from simulature.terrain import (
    UnifiedRootUpliftTerrain,
    creek_center_y,
    creek_half_width,
    trail_center_x,
)
from mesh_builder import (
    EcoFieldSampler,
    MeshBuilder,
    SpatialMeshGrid,
    compute_smooth_normals,
    quat_from_basis,
    sim_to_yup,
)


def sweep_3species_trees_and_roots(
    data,
    terrain: UnifiedRootUpliftTerrain,
    eco: EcoFieldSampler,
    bark_hgt: np.ndarray,
    grid_pine_trunk: SpatialMeshGrid,
    grid_pine_limb: SpatialMeshGrid,
    grid_cedar_trunk: SpatialMeshGrid,
    grid_oak_trunk: SpatialMeshGrid,
    grid_alder_trunk: SpatialMeshGrid,
    grid_dead: SpatialMeshGrid,
    grid_surface_roots: SpatialMeshGrid,
    mb_sub_roots: MeshBuilder,
    mb_myc_ecto: MeshBuilder,
    mb_myc_sapro: MeshBuilder,
) -> None:
    pts_all, rads_all = data["pts"], data["rads"]
    starts, counts, orders, deads = data["br_starts"], data["br_counts"], data["br_orders"], data["br_deads"]
    tree_ids, species_arr, chars_arr, is_root_arr = data["br_tree_ids"], data["br_species"], data["br_fire_char"], data["br_is_root"]
    lobe_n_arr = data["br_lobe_n"] if "br_lobe_n" in data else np.full(len(starts), 6.0, np.float32)
    lobe_ph_arr = data["br_lobe_ph"] if "br_lobe_ph" in data else np.zeros(len(starts), np.float32)
    n_fg = int(data["n_fg_trees"][0])
    IH, IW = bark_hgt.shape

    # Pre-index live foliage shoot positions per foreground Incense Cedar so naturally self-pruned
    # bare lower branches (below the live skirt or >1.25m from any shoot) are pruned cleanly instead of floating bare sticks!
    cedar_shoots_by_tid: dict[int, np.ndarray] = {}
    cedar_min_z: dict[int, float] = {}
    if "shoot_pos" in data and "shoot_tree_ids" in data and "shoot_species" in data:
        sh_p_all = data["shoot_pos"]
        sh_tid_all = data["shoot_tree_ids"]
        sh_sp_all = data["shoot_species"]
        c_mask = (sh_sp_all == SP_CEDAR) & (sh_tid_all < n_fg)
        for c_tid in np.unique(sh_tid_all[c_mask]):
            pts_c = sh_p_all[c_mask & (sh_tid_all == c_tid)]
            if len(pts_c) > 0:
                t_int = int(c_tid)
                cedar_shoots_by_tid[t_int] = pts_c
                cedar_min_z[t_int] = float(pts_c[:, 2].min())

    for b_idx in range(len(starts)):
        tid = int(tree_ids[b_idx])
        order = int(orders[b_idx])
        is_dead = bool(deads[b_idx])
        sp = int(species_arr[b_idx])
        char_h = float(chars_arr[b_idx])
        is_root = bool(is_root_arr[b_idx])
        lobe_n_b = float(lobe_n_arr[b_idx])
        lobe_ph_b = float(lobe_ph_arr[b_idx])
        is_batch = (tid == n_fg)
        if is_batch and order >= 2:
            continue

        s0, k = int(starts[b_idx]), int(counts[b_idx])
        if k < 2:
            continue
        pts = pts_all[s0 : s0 + k]
        rads = rads_all[s0 : s0 + k]
        if sp == SP_CEDAR and order >= 1 and not is_root and not is_dead and not is_batch:
            sh_c = cedar_shoots_by_tid.get(tid)
            if sh_c is not None:
                tip_pt = pts[-1]
                if float(tip_pt[2]) < cedar_min_z[tid] - 0.15:
                    continue
                d2_min = float(np.sum((sh_c - tip_pt[None, :]) ** 2, axis=-1).min())
                if d2_min > 1.25 * 1.25:
                    continue

        if order == 0:
            if is_root:
                n_sides = 14 if tid < 10 else 10
            elif tid == 0:
                n_sides = 144
            elif tid < 10:
                n_sides = 88
            elif not is_batch:
                n_sides = 44
            else:
                n_sides = 12
        elif order == 1:
            n_sides = 9 if not is_batch else 5
        else:
            n_sides = 5

        if order == 0 and not is_root and tid < 20:
            n_sub = 280 if tid == 0 else (160 if tid < 10 else 88)
            ts_old = np.linspace(0.0, 1.0, k, dtype=np.float32)
            ts_new = np.linspace(0.0, 1.0, n_sub, dtype=np.float32)
            pts = np.stack([np.interp(ts_new, ts_old, pts[:, a]) for a in range(3)], axis=-1).astype(np.float32)
            rads = np.interp(ts_new, ts_old, rads).astype(np.float32)
            k = n_sub

        segs = pts[1:] - pts[:-1]
        segl = np.linalg.norm(segs, axis=-1)
        s_cum = np.concatenate([[0.0], np.cumsum(segl)]).astype(np.float32)
        tang = np.zeros_like(pts)
        tang[:-1] = segs / np.maximum(segl[:, None], 1e-6)
        tang[-1] = tang[-2]

        t0 = tang[0]
        ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(t0[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
        u_vec = np.cross(t0, ref); u_vec /= max(float(np.linalg.norm(u_vec)), 1e-6)
        v_vec = np.cross(t0, u_vec); v_vec /= max(float(np.linalg.norm(v_vec)), 1e-6)

        angs = np.linspace(0.0, 2.0 * math.pi, n_sides + 1, dtype=np.float32)
        ca, sa = np.cos(angs), np.sin(angs)
        uf_arr = np.linspace(0.0, 1.0, n_sides + 1, dtype=np.float32)
        u_tiles = max(1.0, round(float(rads[0]) * (0.62 if sp == SP_CEDAR else 1.0) * 2.0 * math.pi / 1.50)) if (order == 0 and not is_root) else 1.0
        # Enable sculptural 3D Gate-3 bark vertex displacement across ALL foreground hero trunks (Pine, Cedar & Oak)!
        do_disp = (order == 0 and not is_root and tid < 28)

        V_sim = np.zeros((k, n_sides + 1, 3), dtype=np.float32)
        UV = np.zeros((k, n_sides + 1, 2), dtype=np.float32)
        if do_disp:
            fx_arr = (uf_arr * u_tiles * IW) % IW
            x0_arr = fx_arr.astype(np.int32) % IW
            x1_arr = (x0_arr + 1) % IW
            wx_arr = fx_arr - np.floor(fx_arr)

        gz_base = terrain.sample(float(pts[0, 0]), float(pts[0, 1]))
        moss_loc = eco.sample("cov_moss", float(pts[0, 0]), float(pts[0, 1]))

        for i in range(k):
            t_cur = tang[i]
            u_vec = u_vec - t_cur * float(np.dot(u_vec, t_cur))
            ul = float(np.linalg.norm(u_vec))
            if ul < 1e-5:
                rf = np.array([1.0, 0.0, 0.0], np.float32) if abs(t_cur[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
                u_vec = np.cross(t_cur, rf); ul = float(np.linalg.norm(u_vec))
            u_vec /= max(ul, 1e-6)
            v_vec = np.cross(t_cur, u_vec); v_vec /= max(float(np.linalg.norm(v_vec)), 1e-6)

            r_i = float(rads[i])
            if order == 0 and not is_root and sp == SP_CEDAR:
                # Realistic tall stately Sierra conifer proportions (eliminates bloated 3m-wide Hershey-kiss cones!)
                r_i *= 0.62
            if order >= 1 and not is_root:
                # Taper ALL live & dead branch tips smoothly to a closed point (zero blunt/hollow pipe ends in macro close-ups!)
                if i == k - 1:
                    r_i = min(r_i, 0.004)
                elif i == k - 2 and k >= 4:
                    r_i = min(r_i, r_i * 0.62)
                if sp == SP_CEDAR and order == 1 and not is_dead:
                    # Slenderize over-thick lower Incense Cedar limbs so they drape gracefully beneath cedar lace
                    r_i *= 0.72
            vv = float(s_cum[i]) / (1.72 if sp in (SP_PINE, SP_CEDAR) else 1.90)
            radial = u_vec[None, :] * ca[:, None] + v_vec[None, :] * sa[:, None]
            z_above = float(pts[i, 2]) - gz_base
            if order == 0 and not is_root and z_above < 2.6:
                # Cycles forest_gallery_v16 subtle organic 5-lobe anatomical root flare (ZERO cartoon elephant-foot cones!)
                root_t = max(0.0, 1.0 - max(0.0, z_above) / 2.6) ** 1.60
                w_az = np.arctan2(radial[:, 1], radial[:, 0])
                lobe_wave = np.cos(lobe_n_b * w_az + lobe_ph_b)
                buttress_gain = (0.20 if sp == SP_CEDAR else 0.16) * (0.45 + 0.55 * np.maximum(-0.35, lobe_wave))
                flute = 1.0 + root_t * buttress_gain
            elif is_root:
                # Subtle organic lumpy gnarled cross-section along exposed surface roots!
                flute = 1.0 + 0.14 * np.cos(3.0 * angs + i * 0.9) + 0.08 * np.sin(5.0 * angs - i * 1.3)
            else:
                flute = 1.0
            r_arr = np.full(n_sides + 1, r_i, dtype=np.float32) * flute
            if do_disp:
                fy = (vv * IH) % IH
                y0 = int(fy) % IH; y1 = (y0 + 1) % IH; wy = fy - math.floor(fy)
                hb = (1.0 - wy) * ((1.0 - wx_arr) * bark_hgt[y0, x0_arr] + wx_arr * bark_hgt[y0, x1_arr]) + wy * ((1.0 - wx_arr) * bark_hgt[y1, x0_arr] + wx_arr * bark_hgt[y1, x1_arr])
                disp_amp = min(0.032, r_i * 0.095) if tid < 10 else min(0.022, r_i * 0.075)
                r_arr += (hb - 0.5) * disp_amp
            V_sim[i] = pts[i][None, :] + radial * r_arr[:, None]
            UV[i, :, 0] = uf_arr * u_tiles
            UV[i, :, 1] = vv

        P = sim_to_yup(V_sim.reshape(-1, 3))
        U = UV.reshape(-1, 2)
        stride = n_sides + 1
        ii, jj = np.meshgrid(np.arange(k - 1, dtype=np.uint32), np.arange(n_sides, dtype=np.uint32), indexing="ij")
        I = np.stack([(ii * stride + jj).ravel(), (ii * stride + jj + 1).ravel(), ((ii + 1) * stride + jj + 1).ravel(), (ii * stride + jj).ravel(), ((ii + 1) * stride + jj + 1).ravel(), ((ii + 1) * stride + jj).ravel()], axis=-1).ravel()
        N = compute_smooth_normals(P, I)
        N_g = N.reshape(k, stride, 3)
        sn = N_g[:, 0, :] + N_g[:, n_sides, :]
        sn /= np.maximum(np.linalg.norm(sn, axis=-1, keepdims=True), 1e-6)
        N_g[:, 0, :] = sn; N_g[:, n_sides, :] = sn
        N = N_g.reshape(-1, 3)

        # AGE-, RADIUS-, FIRE-CHAR-, & APERIODIC WEATHERING VERTEX COLORING (matches Cycles forest_gallery_v16!)
        C = np.ones((len(P), 4), dtype=np.float32)
        z_local = V_sim[:, :, 2].reshape(-1) - gz_base
        r_vert = np.repeat(rads, stride)
        wx_v, wy_v, wz_v = V_sim[:, :, 0].reshape(-1), V_sim[:, :, 1].reshape(-1), V_sim[:, :, 2].reshape(-1)
        w_mod = np.clip(1.0 + 0.10 * np.sin(wx_v * 0.75 + wz_v * 0.42 + tid * 1.3) * np.cos(wy_v * 0.82 - wz_v * 0.37) + 0.05 * np.sin(wx_v * 2.1 - wy_v * 1.9 + wz_v * 1.15), 0.84, 1.14)
        C[:, 0] *= w_mod; C[:, 1] *= w_mod; C[:, 2] *= w_mod
        if not is_dead:
            # 1) Authentic Sierra weathered/wildfire-charred lower trunk collar (0..2.2m, matching Cycles forest_gallery_v16!)
            if order == 0 and not is_root:
                eff_char = max(char_h, 1.65)
                uphill = np.clip(-N[:, 2] * 0.45 + 0.55, 0.25, 1.0)
                char_eff = np.clip(1.0 - np.maximum(0.0, z_local) / np.maximum(0.35, eff_char * (0.68 + 0.45 * uphill)), 0.0, 1.0) ** 1.65
                char_str = 0.72 if char_h > 0.15 else 0.44
                C[:, 0] *= (1.0 - char_str * char_eff)
                C[:, 1] *= (1.0 - (char_str + 0.02) * char_eff)
                C[:, 2] *= (1.0 - (char_str + 0.04) * char_eff)
            # 2) Young thin upper-trunk / branch bark shifts cooler & darker shaded brown!
            if sp == SP_PINE and not is_root:
                young = np.clip((0.18 - r_vert) / 0.14, 0.0, 1.0)
                C[:, 0] *= (1.0 - 0.24 * young)
                C[:, 1] *= (1.0 - 0.16 * young)
                C[:, 2] *= (1.0 - 0.08 * young)
            elif sp == SP_CEDAR and order >= 1 and not is_root:
                C[:, 0] *= 0.56
                C[:, 1] *= 0.58
                C[:, 2] *= 0.62
            # 3) Subtle muted woodland moss on exposed roots & damp lower collars (zero neon paint!)
            if is_root or (order == 0 and moss_loc > 0.35):
                up_n = np.clip((N[:, 1] - 0.35) / 0.55, 0.0, 1.0) if is_root else np.clip(1.0 - np.maximum(0.0, z_local) / 0.65, 0.0, 1.0) * np.clip(-N[:, 2] * 0.6 + 0.5, 0.0, 1.0)
                m_b = np.clip(up_n * (moss_loc * 0.85 + (0.22 if is_root else 0.0)), 0.0, 0.55)
                C[:, 0] = C[:, 0] * (1.0 - m_b) + 0.055 * m_b
                C[:, 1] = C[:, 1] * (1.0 - m_b) + 0.098 * m_b
                C[:, 2] = C[:, 2] * (1.0 - m_b) + 0.028 * m_b
        # 4) ICONIC YOSEMITE NEON-CHARTREUSE WOLF LICHEN (Letharia vulpina) above winter snowline (z > 2.2m) on shaded north bark & snags!
        if not is_root and (order == 0 or is_dead):
            snow_m = np.clip((z_local - 2.15) / 1.4, 0.0, 1.0) * np.clip((11.5 - z_local) / 4.5, 0.25, 1.0)
            north_f = np.clip(-N[:, 2] * 0.85 + 0.25, 0.0, 1.0)
            patch_l = np.clip(np.sin(P[:, 0] * 3.1 + P[:, 1] * 2.4 + tid * 1.3) * np.cos(P[:, 2] * 2.9 - P[:, 1] * 1.8), 0.0, 1.0)
            w_lich = np.clip(snow_m * north_f * (patch_l ** 2.2) * (0.72 if is_dead else (0.52 if sp in (SP_PINE, SP_CEDAR) else 0.18)), 0.0, 0.78)
            C[:, 0] = C[:, 0] * (1.0 - w_lich) + 0.34 * w_lich
            C[:, 1] = C[:, 1] * (1.0 - w_lich) + 0.54 * w_lich
            C[:, 2] = C[:, 2] * (1.0 - w_lich) + 0.035 * w_lich

        bx_c, by_c = float(pts[0, 0]), float(pts[0, 1])
        if is_root:
            # Exposed surface roots go into pass-through SurfaceRootButtresses (terrain_height.bin smoothly carries feet/wheels over root mounds!)
            grid_surface_roots.get(bx_c, by_c).add_chunk(P, N, U, I, C)
        elif is_dead:
            grid_dead.get(bx_c, by_c).add_chunk(P, N, U, I, C)
        elif sp == SP_CEDAR:
            grid_cedar_trunk.get(bx_c, by_c).add_chunk(P, N, U, I, C)
        elif sp == SP_OAK:
            grid_oak_trunk.get(bx_c, by_c).add_chunk(P, N, U, I, C)
        elif sp == SP_ALDER:
            grid_alder_trunk.get(bx_c, by_c).add_chunk(P, N, U, I, C)
        elif order == 0:
            grid_pine_trunk.get(bx_c, by_c).add_chunk(P, N, U, I, C)
        else:
            grid_pine_limb.get(bx_c, by_c).add_chunk(P, N, U, I, C)

    # B) SWEEP EXPLICIT 3D UNDERGROUND HYDROTROPIC ROOTS (for CybrVybe Subsurface Mycelium X-Ray Mode!)
    sr_pts, sr_starts, sr_counts = data["sub_root_pts"], data["sub_root_starts"], data["sub_root_counts"]
    n_sr = 5
    angs_s = np.linspace(0.0, 2.0 * math.pi, n_sr + 1, dtype=np.float32)
    for si in range(len(sr_starts)):
        s0, ks = int(sr_starts[si]), int(sr_counts[si])
        if ks < 2:
            continue
        p_s = sr_pts[s0 : s0 + ks]
        V_s = np.zeros((ks, n_sr + 1, 3), np.float32)
        for j in range(ks):
            f = j / float(ks - 1)
            r_j = 0.095 * ((1.0 - 0.76 * f) ** 1.1)
            t_j = p_s[min(ks - 1, j + 1)] - p_s[max(0, j - 1)]
            t_j /= max(float(np.linalg.norm(t_j)), 1e-6)
            rf = np.array([1.0, 0.0, 0.0], np.float32) if abs(t_j[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
            u_j = np.cross(t_j, rf); u_j /= max(float(np.linalg.norm(u_j)), 1e-6)
            v_j = np.cross(t_j, u_j)
            V_s[j] = p_s[j][None, :] + (u_j[None, :] * np.cos(angs_s)[:, None] + v_j[None, :] * np.sin(angs_s)[:, None]) * r_j
        P_s = sim_to_yup(V_s.reshape(-1, 3))
        st_s = n_sr + 1
        ii_s, jj_s = np.meshgrid(np.arange(ks - 1, dtype=np.uint32), np.arange(n_sr, dtype=np.uint32), indexing="ij")
        I_s = np.stack([(ii_s * st_s + jj_s).ravel(), (ii_s * st_s + jj_s + 1).ravel(), ((ii_s + 1) * st_s + jj_s + 1).ravel(), (ii_s * st_s + jj_s).ravel(), ((ii_s + 1) * st_s + jj_s + 1).ravel(), ((ii_s + 1) * st_s + jj_s).ravel()], axis=-1).ravel()
        C_s = np.tile(np.array([0.48, 0.30, 0.16, 1.0], np.float32), (len(P_s), 1))
        mb_sub_roots.add_chunk(P_s, compute_smooth_normals(P_s, I_s), np.zeros((len(P_s), 2), np.float32), I_s, C_s)

    # C) SWEEP 4,200 ORGANIC MEANDERING FILAMENTOUS 3D MYCELIUM HYPHAL HIGHWAYS (Dual-Color Bioluminescent Guilds!)
    mp0, mp1, mrad, mguild, mfc, mfn = data["myc_p0"], data["myc_p1"], data["myc_rad"], data["myc_guild"], data["myc_flux_c"], data["myc_flux_np"]
    fc_norm = mfc / max(float(np.percentile(mfc, 95)) if len(mfc) else 1.0, 1e-5)
    fn_norm = mfn / max(float(np.percentile(mfn, 95)) if len(mfn) else 1.0, 1e-5)
    a4 = np.array([0.0, 1.5708, 3.1416, 4.7124], dtype=np.float32)
    ca4, sa4 = np.cos(a4), np.sin(a4)
    ep_list, ei_list, ec_list, vc_e = [], [], [], 0
    sp_list, si_list, sc_list, vc_s = [], [], [], 0
    n_sub = 5  # 5-segment organically meandering fungal hyphal filament (ZERO rigid straight wireframe sticks!)
    for k in range(len(mp0)):
        p0, p1 = mp0[k], mp1[k]
        d = p1 - p0
        dl = float(np.linalg.norm(d))
        if dl < 0.05:
            continue
        d /= dl
        rf = np.array([1.0, 0.0, 0.0], np.float32) if abs(d[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
        u_m = np.cross(d, rf); u_m /= max(float(np.linalg.norm(u_m)), 1e-6)
        v_m = np.cross(d, u_m)
        # Slim delicate filamentous rhizomorph radius, gently thicker at anastomosing junctions!
        r_base = float(mrad[k]) * 0.64
        g_id = int(mguild[k])
        glow = float(np.clip(0.65 + 0.85 * max(float(fc_norm[k]), float(fn_norm[k])), 0.65, 1.45))
        # Deterministic organic fungal wave per hyphal cord
        ph1 = float((k * 1.6180339) % 6.28318)
        ph2 = float((k * 2.7182818) % 6.28318)
        amp_u = min(0.45, dl * 0.14) * math.sin(ph1)
        amp_v = min(0.28, dl * 0.09) * math.cos(ph2)
        col_m = [1.0 * glow, 0.58 * glow, 0.12 * glow, 1.0] if g_id == 1 else [0.16 * glow, 0.90 * glow, 1.0 * glow, 1.0]
        rings = []
        for s_i in range(n_sub + 1):
            t_s = s_i / float(n_sub)
            env_s = math.sin(t_s * math.pi)
            c_pt = (
                p0 * (1.0 - t_s) + p1 * t_s
                + u_m * (amp_u * env_s + 0.06 * dl * math.sin(t_s * 2.0 * math.pi + ph1) * env_s)
                + v_m * (amp_v * env_s)
                + np.array([0.0, 0.0, -0.05 * min(1.0, dl * 0.35) * env_s], np.float32)
            )
            r_s = r_base * (1.28 - 0.44 * env_s)
            rings.append([c_pt + (u_m * ca4[j] + v_m * sa4[j]) * r_s for j in range(4)])
        if g_id == 1:
            for r_cur in rings:
                sp_list.extend(r_cur); sc_list.extend([col_m] * 4)
            for s_i in range(n_sub):
                b0, b1 = vc_s + s_i * 4, vc_s + (s_i + 1) * 4
                for j in range(4):
                    jn = (j + 1) % 4
                    si_list.extend([b0 + j, b0 + jn, b1 + jn, b0 + j, b1 + jn, b1 + j])
            vc_s += (n_sub + 1) * 4
        else:
            for r_cur in rings:
                ep_list.extend(r_cur); ec_list.extend([col_m] * 4)
            for s_i in range(n_sub):
                b0, b1 = vc_e + s_i * 4, vc_e + (s_i + 1) * 4
                for j in range(4):
                    jn = (j + 1) % 4
                    ei_list.extend([b0 + j, b0 + jn, b1 + jn, b0 + j, b1 + jn, b1 + j])
            vc_e += (n_sub + 1) * 4
    if ep_list:
        PE = sim_to_yup(np.asarray(ep_list, np.float32)); IE = np.asarray(ei_list, np.uint32)
        mb_myc_ecto.add_chunk(PE, compute_smooth_normals(PE, IE), np.zeros((len(PE), 2), np.float32), IE, np.asarray(ec_list, np.float32))
    if sp_list:
        PS = sim_to_yup(np.asarray(sp_list, np.float32)); IS = np.asarray(si_list, np.uint32)
        mb_myc_sapro.add_chunk(PS, compute_smooth_normals(PS, IS), np.zeros((len(PS), 2), np.float32), IS, np.asarray(sc_list, np.float32))


# =============================================================================
# 3) 4-SPECIES HIGH-PERFORMANCE COMPOUND BOTANICAL CANOPY CLUSTERS
#    (PINE + INCENSE CEDAR + CALIFORNIA BLACK OAK + RIPARIAN WHITE ALDER!)
#    6x fewer TLAS nodes & 8x fewer redundant micro-tris with FULLER crowns!
# =============================================================================
def build_3species_canopies(
    data,
    mb_pine_boughs: list[MeshBuilder],   # 6 prototypes (0..5)
    mb_cedar_boughs: list[MeshBuilder],  # 3 prototypes (6..8)
    mb_oak_boughs: list[MeshBuilder],    # 3 prototypes (9..11)
    mb_alder_boughs: list[MeshBuilder],  # 3 prototypes (12..14)
) -> list[tuple[int, list[float], list[float], float]]:
    rng = np.random.default_rng(7701)

    # Pure-procedural 3D woody twig + curved cambered multi-plane botanical boughs with volumetric crown normals
    # mapped to 4x 1024^2 alpha-masked RGBA+Normal botanical atlases (Ada Hardware 4-State OMM accelerated!)
    build_botanical_bough_prototypes(
        mb_pine_boughs, mb_cedar_boughs, mb_oak_boughs, mb_alder_boughs,
        sim_to_yup, compute_smooth_normals,
        crown_density=1.25,
    )

    # Keep 100% of ALL shoots within 45m of camp/creek (ZERO bare foreground branches!) + 18k far hillside shoots (~53k total!)
    spos, sdir, sscl, svar, stids, ssp = (
        data["shoot_pos"], data["shoot_dir"], data["shoot_scl"], data["shoot_var"], data["shoot_tree_ids"], data["shoot_species"]
    )
    near_mask = (np.abs(spos[:, 0]) < 48.0) & (spos[:, 1] > -42.0) & (spos[:, 1] < 58.0)
    near_idx = np.where(near_mask)[0]
    far_idx = np.where(~near_mask)[0]
    keep_far = min(len(far_idx), 34000)
    if len(far_idx) > keep_far:
        far_idx = rng.choice(far_idx, size=keep_far, replace=False)
    sel = np.concatenate([near_idx, far_idx])

    nodes = []
    for idx in sel:
        sp = int(ssp[idx])
        sx_s, sy_s, sz_s = float(spos[idx, 0]), float(spos[idx, 1]), float(spos[idx, 2])
        # Natural sunlit Yosemite riparian sky corridor directly over the bridge & waterfall pool (without shaving adjacent tall cedar crowns!)
        if -16.5 < sx_s < 6.0 and abs(sy_s - creek_center_y(sx_s)) < 1.55 and sz_s < 4.5:
            continue
        p_y = sim_to_yup(spos[idx : idx + 1])[0]
        d_y = sim_to_yup(sdir[idx : idx + 1])[0]
        dl = float(np.linalg.norm(d_y))
        if dl < 1e-5:
            continue
        d_y /= dl
        rf = np.array([1.0, 0.0, 0.0], np.float32) if abs(d_y[0]) < 0.85 else np.array([0.0, 0.0, 1.0], np.float32)
        ux = np.cross(d_y, rf); ux /= max(float(np.linalg.norm(ux)), 1e-6)
        vz = np.cross(ux, d_y)
        q = quat_from_basis(ux, vz, -d_y)
        # TRUE 3D opaque Ponderosa needles + lush Ada-OMM Incense Cedar lace fans + deep woodland Oak/Alder!
        if sp == SP_PINE:
            is_near_s = abs(sx_s) < 48.0 and -42.0 < sy_s < 58.0
            raw_s = min(float(sscl[idx]), 1.60)
            scl = round(raw_s * (1.22 if is_near_s else 1.78) * float(rng.uniform(0.90, 1.12)), 4)
            # Horizontal Ponderosa bough pad orientation + organic axial roll (matches Cycles forest_gallery_v16!)
            d_hor = np.array([d_y[0], d_y[1] * 0.56 + 0.30, d_y[2]], np.float32)
            d_hor /= max(float(np.linalg.norm(d_hor)), 1e-5)
            rf = np.array([1.0, 0.0, 0.0], np.float32) if abs(d_hor[0]) < 0.85 else np.array([0.0, 0.0, 1.0], np.float32)
            ux0 = np.cross(d_hor, rf); ux0 /= max(float(np.linalg.norm(ux0)), 1e-6)
            vz0 = np.cross(ux0, d_hor)
            roll_a = float(rng.uniform(0.0, 6.283))
            cr_a, sr_a = math.cos(roll_a), math.sin(roll_a)
            ux = ux0 * cr_a + vz0 * sr_a
            vz = -ux0 * sr_a + vz0 * cr_a
            q = quat_from_basis(ux, vz, -d_hor)
            # Height & sun-stratified tiering -> deep dark velvety grove interior + sunlit feathery upper/outer tips!
            sun_f = max(0.0, min(1.0, (sz_s - 5.0) / 17.0)) * 0.65 + (0.35 if sy_s < -8.0 else 0.0) + float(rng.uniform(-0.18, 0.18))
            if sun_f < 0.32:
                proto_id = int(svar[idx]) % 2              # Deep shadow tiers 0, 1
            elif sun_f < 0.70:
                proto_id = 2 + (int(svar[idx]) % 2)        # Mid Yosemite emerald tiers 2, 3
            else:
                proto_id = 4 + (int(svar[idx]) % 2)        # Sunlit tips / cone-bearing boughs 4, 5
            nodes.append((proto_id, [round(float(p_y[0]), 4), round(float(p_y[1]), 4), round(float(p_y[2]), 4)], q, scl))
            # Add 1 lush companion inner/lateral pine pad on foreground pines so crowns are full & opaque-silhouetted like forest_gallery_v16!
            if is_near_s:
                lat_p = p_y - d_hor * (0.48 * scl) + ux * float(rng.uniform(-0.28, 0.28)) + np.array([0.0, float(rng.uniform(-0.14, 0.16)), 0.0], np.float32)
                q2 = quat_from_basis(vz, -ux, -d_hor)
                p2_id = max(0, proto_id - 1) if proto_id >= 2 else proto_id
                nodes.append((p2_id, [round(float(lat_p[0]), 4), round(float(lat_p[1]), 4), round(float(lat_p[2]), 4)], q2, round(scl * 0.94, 4)))
            continue
        elif sp == SP_CEDAR:
            raw_s = min(float(sscl[idx]), 1.38)
            scl = round(raw_s * 1.12 * float(rng.uniform(0.90, 1.10)), 4)
            sun_f = max(0.0, min(1.0, (sz_s - 5.0) / 17.0)) * 0.65 + (0.35 if sy_s < -8.0 else 0.0) + float(rng.uniform(-0.18, 0.18))
            proto_id = 6 if sun_f < 0.36 else (7 if sun_f < 0.72 else 8)
        else:
            raw_s = min(float(sscl[idx]), 1.15)
            scl_k = 0.78 if sp == SP_OAK else 0.74
            scl = round(raw_s * scl_k * float(rng.uniform(0.90, 1.10)), 4)
            proto_id = (9 + (int(svar[idx]) % 3)) if sp == SP_OAK else (12 + (int(svar[idx]) % 3))
        nodes.append((proto_id, [round(float(p_y[0]), 4), round(float(p_y[1]), 4), round(float(p_y[2]), 4)], q, scl))

        # Drape 1 extra cascading mid-branch cedar lace bough along lower foreground Incense Cedar limbs
        if sp == SP_CEDAR and abs(sx_s) < 36.0 and -36.0 < sy_s < 42.0 and sz_s < 16.0:
            p_in = p_y - d_y * (0.52 * scl) + np.array([0.0, -0.14, 0.0], np.float32)
            sx_in, sy_in, sz_in = float(p_in[0]), float(-p_in[2]), float(p_in[1])
            if not (-16.5 < sx_in < 6.0 and abs(sy_in - creek_center_y(sx_in)) < 1.55 and sz_in < 4.5):
                d_in = d_y * 0.85 + np.array([0.0, -0.32, 0.0], np.float32)
                d_in /= max(float(np.linalg.norm(d_in)), 1e-6)
                rf_i = np.array([1.0, 0.0, 0.0], np.float32) if abs(d_in[0]) < 0.85 else np.array([0.0, 0.0, 1.0], np.float32)
                ux_i = np.cross(d_in, rf_i); ux_i /= max(float(np.linalg.norm(ux_i)), 1e-6)
                vz_i = np.cross(ux_i, d_in)
                q_in = quat_from_basis(ux_i, vz_i, -d_in)
                proto_in = 6  # Deep dark interior cedar shadow skirt!
                scl_in = round(scl * float(rng.uniform(0.88, 1.04)), 4)
                nodes.append((proto_in, [round(float(p_in[0]), 4), round(float(p_in[1]), 4), round(float(p_in[2]), 4)], q_in, scl_in))

    print(f"  [4-Species Botanical Canopies] Hardware-instanced {len(nodes):,} pure-procedural OMM Pine/Cedar/Oak/Alder boughs (15 BLAS protos)")
    return nodes


# =============================================================================
# 4) 100% ECOLOGICALLY SAMPLED FOREST FLOOR: ROCKS, LOGS, MOSS, SEDGES, FLOWERS,
#    FERNS, BUSHES, EMERGENT MUSHROOMS & CONKS, FALLEN TWIGS & PINE DUFF!
# =============================================================================
def build_ecological_forest_floor(
    data,
    terrain: UnifiedRootUpliftTerrain,
    eco: EcoFieldSampler,
    grid_rocks: SpatialMeshGrid,
    mb_log: MeshBuilder,
    grid_grass: SpatialMeshGrid,
    grid_duff: SpatialMeshGrid,
    grid_fern: SpatialMeshGrid,
    grid_shrub: SpatialMeshGrid,
    grid_riparian: SpatialMeshGrid,
    grid_moss: SpatialMeshGrid,
    grid_wildflower: SpatialMeshGrid,
    grid_mushroom: SpatialMeshGrid,
    grid_twig: SpatialMeshGrid,
    grid_camp_micro: SpatialMeshGrid,
    grid_pinecones: SpatialMeshGrid,
) -> None:
    rng = np.random.default_rng(7718)

    # 1) ECOLOGICALLY PLACED GRANITE BOULDERS + HILLSIDE TALUS SCREE FIELDS (sampled strictly from rockiness_R!)
    def add_forest_rock(x: float, y: float, rad: float, moss_amt: float, target_grid: SpatialMeshGrid | None = None) -> None:
        gz = terrain.sample(x, y)
        n_lat, n_lon = 5, 8
        planes = []
        for _ in range(9):
            pd = rng.normal(0.0, 1.0, 3).astype(np.float32); pd /= max(float(np.linalg.norm(pd)), 1e-6)
            planes.append((pd, float(rng.uniform(0.58, 0.90))))
        yaw = float(rng.uniform(0, 6.283)); cy_r, sy_r = math.cos(yaw), math.sin(yaw)
        rx, ry, rz = rad * float(rng.uniform(0.85, 1.45)), rad * float(rng.uniform(0.75, 1.25)), rad * float(rng.uniform(0.45, 0.85))
        verts = []
        for la in range(n_lat + 1):
            th = la * math.pi / n_lat; st, ct = math.sin(th), math.cos(th)
            for lo in range(n_lon):
                ph = lo * (2.0 * math.pi / n_lon)
                pt = np.array([st * math.cos(ph), st * math.sin(ph), ct], np.float32)
                for pd, dmax in planes:
                    pr = float(np.dot(pt, pd))
                    if pr > dmax:
                        pt -= pd * (pr - dmax) * 0.88
                px, py, pz = float(pt[0]) * rx, float(pt[1]) * ry, float(pt[2]) * rz
                verts.append([x + px * cy_r - py * sy_r, y + px * sy_r + py * cy_r, gz - rz * 0.34 + pz])
        V = np.asarray(verts, np.float32)
        tris = []
        for la in range(n_lat):
            for lo in range(n_lon):
                ln = (lo + 1) % n_lon
                a, b, c, d = la * n_lon + lo, la * n_lon + ln, (la + 1) * n_lon + lo, (la + 1) * n_lon + ln
                if la > 0: tris.append([a, d, b])
                if la < n_lat - 1: tris.append([a, c, d])
        T = np.asarray(tris, np.uint32)
        P_y = sim_to_yup(V[T].reshape(-1, 3))
        v0, v1, v2 = P_y[0::3], P_y[1::3], P_y[2::3]
        fn = np.cross(v1 - v0, v2 - v0); fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-6)
        N_y = np.repeat(fn, 3, axis=0)
        U_y = np.stack([P_y[:, 0] * 0.85 + P_y[:, 2] * 0.4, P_y[:, 1] * 0.9], axis=-1).astype(np.float32)
        up_north = np.clip((N_y[:, 1] - 0.30) / 0.55, 0.0, 1.0) * np.clip(-N_y[:, 2] * 0.35 + 0.78, 0.35, 1.0)
        m_cap = np.clip(moss_amt * up_north, 0.0, 0.88)
        sh = float(rng.uniform(0.70, 1.18))
        C_y = np.ones((len(P_y), 4), dtype=np.float32)
        C_y[:, 0] = (0.78 * sh) * (1.0 - m_cap) + 0.055 * m_cap
        C_y[:, 1] = (0.76 * sh) * (1.0 - m_cap) + 0.135 * m_cap
        C_y[:, 2] = (0.73 * sh) * (1.0 - m_cap) + 0.028 * m_cap
        (target_grid if target_grid is not None else grid_rocks).get(x, y).add_chunk(P_y, N_y, U_y, np.arange(len(P_y), dtype=np.uint32), C_y)

    rx_s, ry_s = eco.importance_sample_xy(eco.fields["rockiness_R"] + 0.12, 460, rng, x_lim=(-52.0, 52.0), y_lim=(-36.0, 72.0))
    for i in range(len(rx_s)):
        x, y = float(rx_s[i]), float(ry_s[i])
        if -38.0 <= y <= 65.0 and abs(x - trail_center_x(y)) < 2.2:
            continue
        if abs(y - creek_center_y(x)) < creek_half_width(x) * 1.05:
            continue
        if (x + 1.5) ** 2 + (y + 30.8) ** 2 < 2.4 ** 2:
            continue
        r_val = eco.sample("rockiness_R", x, y)
        rad = float(rng.uniform(0.42, 1.35)) if (i < 110 and r_val > 0.35) else float(rng.uniform(0.10, 0.34))
        moss_a = float(np.clip(eco.sample("cov_moss", x, y) * 1.65, 0.0, 0.92))
        add_forest_rock(x, y, rad, moss_a)

    # 240 Rugged Hillside Granite Talus & Scree Outcrops carpeting the upper Yosemite valley slopes (y = 42..152m)!
    for _ in range(240):
        hx = float(rng.uniform(-76.0, 76.0))
        hy = float(rng.uniform(42.0, 152.0))
        rad_h = float(rng.uniform(0.65, 2.45))
        add_forest_rock(hx, hy, rad_h, moss_amt=0.18)

    # 380 Micro/CampGravel 3D river pebbles & trailside stones right around camp clearing & bridge approaches (24m HW distance cull!)
    for _ in range(380):
        if rng.random() < 0.65:
            px_g = float(rng.uniform(-12.0, 12.0))
            py_g = float(rng.uniform(-36.5, -22.5))
        else:
            px_g = float(rng.uniform(-9.0, 11.0))
            py_g = float(rng.uniform(-22.0, -10.5))
        if abs(py_g - creek_center_y(px_g)) < creek_half_width(px_g) * 0.96:
            continue
        add_forest_rock(px_g, py_g, float(rng.uniform(0.032, 0.088)), moss_amt=0.12, target_grid=grid_camp_micro)

    # 2) EMERGENT DECAYING FALLEN NURSE LOGS (anchored strictly to exact uplifted terrain + mossy top!)
    for lg in data["nurse_logs"]:
        lx, ly, llen, lrad, lyaw, decay = float(lg[0]), float(lg[1]), float(lg[2]), float(lg[3]), float(lg[4]), float(lg[5])
        if abs(lx) > 65.0 or ly > 85.0 or abs(ly - creek_center_y(lx)) < 3.2:
            continue
        if -38.0 <= ly <= 65.0 and abs(lx - trail_center_x(ly)) < 3.4:
            continue
        dx, dy = math.cos(lyaw), math.sin(lyaw)
        px, py = -dy, dx
        ns, nr = 16, 12
        angs = np.linspace(0, 2 * math.pi, nr + 1, dtype=np.float32)
        V = np.zeros((ns, nr + 1, 3), np.float32); UV = np.zeros((ns, nr + 1, 2), np.float32)
        for si in range(ns):
            sf = si / float(ns - 1); sm = (sf - 0.5) * llen
            cx, cy = lx + dx * sm, ly + dy * sm
            r_s = lrad * (1.15 - 0.42 * sf)
            cz = terrain.sample(cx, cy) + r_s * 0.28
            V[si, :, 0] = cx + px * np.cos(angs) * r_s; V[si, :, 1] = cy + py * np.cos(angs) * r_s; V[si, :, 2] = cz + np.sin(angs) * r_s
            UV[si, :, 0] = np.linspace(0, 1.0, nr + 1); UV[si, :, 1] = sf * 2.5
        P = sim_to_yup(V.reshape(-1, 3)); st = nr + 1
        ii, jj = np.meshgrid(np.arange(ns - 1, dtype=np.uint32), np.arange(nr, dtype=np.uint32), indexing="ij")
        I = np.stack([ii * st + jj, ii * st + jj + 1, (ii + 1) * st + jj + 1, ii * st + jj, (ii + 1) * st + jj + 1, (ii + 1) * st + jj], axis=-1).ravel()
        N = compute_smooth_normals(P, I)
        moss_lg = float(np.clip(eco.sample("cov_moss", lx, ly) * 1.3 + decay * 0.45, 0.15, 0.90))
        up = (np.clip(N[:, 1], 0.0, 1.0) ** 1.4) * moss_lg
        C = np.ones((len(P), 4), dtype=np.float32)
        C[:, 0] = 0.72 * (1.0 - up) + 0.055 * up
        C[:, 1] = 0.68 * (1.0 - up) + 0.145 * up
        C[:, 2] = 0.60 * (1.0 - up) + 0.030 * up
        mb_log.add_chunk(P, N, UV.reshape(-1, 2), I, C)

    # 3) 24,000 ECOLOGICALLY SAMPLED SMOOTH 2-SEGMENT ARCHED SIERRA BUNCHGRASS (matching forest_gallery_v16 golden meadow!)
    grass_protos = []
    for gp_idx in range(3):
        gp, gi, g_t, g_bv = [], [], [], []
        vc_g = 0
        for k in range(18):
            a = k * (2.0 * math.pi / 18.0) + float(rng.uniform(-0.30, 0.30))
            da, pa = np.array([math.cos(a), math.sin(a), 0.0], np.float32), np.array([-math.sin(a), math.cos(a), 0.0], np.float32)
            hs = (1.14 if gp_idx == 0 else (0.94 if gp_idx == 1 else 0.74))
            hb, arch = float(rng.uniform(0.16, 0.40)) * hs, float(rng.uniform(0.18, 0.42)) * hs
            b0 = da * float(rng.uniform(0.005, 0.18)) + np.array([0.0, 0.0, -0.02], np.float32)
            tw = pa * float(rng.uniform(-0.04, 0.04))
            p1 = b0 + da * (arch * 0.45) + tw * 0.45 + np.array([0.0, 0.0, hb * 0.66], np.float32)
            tip = b0 + da * arch + tw + np.array([0.0, 0.0, hb * 0.40], np.float32)
            w0 = float(rng.uniform(0.0046, 0.0066))
            gp.extend([b0 - pa * w0, b0 + pa * w0, p1 + pa * (w0 * 0.56), p1 - pa * (w0 * 0.56), tip])
            gi.extend([vc_g, vc_g + 1, vc_g + 2, vc_g, vc_g + 2, vc_g + 3, vc_g + 3, vc_g + 2, vc_g + 4])
            g_t.extend([0.0, 0.0, 0.55, 0.55, 1.0]); g_bv.extend([float(rng.uniform(-0.22, 0.22))] * 5); vc_g += 5
        GP = np.array(gp, np.float32); GI = np.array(gi, np.uint32)
        GN = compute_smooth_normals(GP, GI) * 0.78 + np.array([0.0, 0.0, 0.62], np.float32)[None, :]
        GN /= np.maximum(np.linalg.norm(GN, axis=-1, keepdims=True), 1e-6)
        grass_protos.append((GP, GN, np.zeros((len(GP), 2), np.float32), GI, np.array(g_t, np.float32)[:, None], np.array(g_bv, np.float32)[:, None]))

    # Exact Cycles forest_gallery_v16 warm golden-straw Sierra fescue & muted olive-sage grass!
    g_gold_root, g_gold_tip = np.array([0.062, 0.048, 0.020], np.float32), np.array([0.215, 0.158, 0.064], np.float32)
    g_grn_root, g_grn_tip = np.array([0.024, 0.046, 0.014], np.float32), np.array([0.086, 0.106, 0.034], np.float32)
    g_field = eco.fields["cov_grass_green"] + eco.fields["cov_grass_gold"] * 1.35 + 0.28 * eco.fields["cov_riparian"]
    gx_s, gy_s = eco.importance_sample_xy(g_field, 29000, rng, x_lim=(-44.0, 44.0), y_lim=(-42.0, 56.0))
    grass_placed = 0
    for i in range(len(gx_s)):
        if grass_placed >= 24000:
            break
        x, y = float(gx_s[i]), float(gy_s[i])
        dt_r = abs(x - trail_center_x(y))
        if dt_r < 1.52 and -38.0 <= y <= 65.0:
            if not (dt_r < 0.38 and rng.random() < 0.25):
                continue
        if abs(y - creek_center_y(x)) < creek_half_width(x) * 0.94:
            continue
        if (x + 1.5) ** 2 + (y + 30.8) ** 2 < 1.65 ** 2:
            continue
        z = terrain.sample(x, y) - 0.015
        scl = float(rng.uniform(0.58, 1.38)) * (0.45 if dt_r < 0.45 else 1.0)
        yaw = float(rng.uniform(0, 6.283)); cy_r, sy_r = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy_r, -sy_r, 0], [sy_r, cy_r, 0], [0, 0, 1]], np.float32)
        GP, GN, GU, GI, GT, GBV = grass_protos[grass_placed % 3]
        wp = (GP * scl) @ R.T + np.array([x, y, z], np.float32); wn = GN @ R.T
        cg = eco.sample("cov_grass_green", x, y) + eco.sample("cov_riparian", x, y)
        cd = eco.sample("cov_grass_gold", x, y)
        yp = cd / max(cg + cd + 1e-4, 1e-4)
        yp_c = np.clip(yp + float(rng.uniform(-0.12, 0.12)) + GBV, 0.0, 1.0)
        c_rt = g_grn_root[None, :] * (1.0 - yp_c) + g_gold_root[None, :] * yp_c
        c_tp = g_grn_tip[None, :] * (1.0 - yp_c) + g_gold_tip[None, :] * yp_c
        wc = np.ones((len(GP), 4), dtype=np.float32)
        wc[:, :3] = np.clip((c_rt * (1.0 - GT) + c_tp * GT) * float(rng.uniform(0.84, 1.18)), 0.012, 0.45)
        grid_grass.get(x, y).add_chunk(sim_to_yup(wp), sim_to_yup(wn), GU, GI, wc)
        grass_placed += 1

    # 4) 14,000 ECOLOGICALLY SAMPLED 3D FALLEN PINE-NEEDLE DUFF MATS (tight 26m spatial tiles + 68m HW distance cull!)
    duff_protos = []
    for _ in range(2):
        dp_p, dp_i, dp_c = [], [], []
        vc_d = 0
        for _ in range(26):
            az = float(rng.uniform(0.0, 6.283))
            ox, oy = float(rng.uniform(-0.72, 0.72)), float(rng.uniform(-0.72, 0.72))
            ln, w_n = float(rng.uniform(0.17, 0.30)), float(rng.uniform(0.0032, 0.0052))
            dx, dy = math.cos(az), math.sin(az)
            rl = float(rng.uniform(-0.52, 0.52))
            px, py, pzr = -dy * w_n * math.cos(rl), dx * w_n * math.cos(rl), w_n * math.sin(rl)
            z0, z1 = float(rng.uniform(0.003, 0.016)), float(rng.uniform(0.006, 0.032))
            dp_p.extend([[ox - px, oy - py, z0 - pzr], [ox + px, oy + py, z0 + pzr], [ox + dx * ln, oy + dy * ln, z1]])
            dp_i.extend([vc_d, vc_d + 1, vc_d + 2])
            rp, sh = float(rng.random()), float(rng.uniform(0.80, 1.22))
            col_n = [0.22 * sh, 0.16 * sh, 0.076 * sh, 1.0] if rp < 0.44 else ([0.13 * sh, 0.072 * sh, 0.028 * sh, 1.0] if rp < 0.80 else [0.058 * sh, 0.030 * sh, 0.014 * sh, 1.0])
            dp_c.extend([col_n, col_n, [col_n[0] * 1.12, col_n[1] * 1.10, col_n[2] * 1.06, 1.0]])
            vc_d += 3
        DP = np.array(dp_p, np.float32); DI = np.array(dp_i, np.uint32); DC = np.array(dp_c, np.float32)
        DN = compute_smooth_normals(DP, DI); DN = np.where(DN[:, 2:3] < 0.0, -DN, DN)
        duff_protos.append((DP, DN, np.zeros((len(DP), 2), np.float32), DI, DC))

    dx_s, dy_s = eco.importance_sample_xy(eco.fields["duff_D"] ** 1.15, 16500, rng, x_lim=(-54.0, 54.0), y_lim=(-24.0, 72.0))
    duff_placed = 0
    for i in range(len(dx_s)):
        if duff_placed >= 14000:
            break
        x, y = float(dx_s[i]), float(dy_s[i])
        if abs(y - creek_center_y(x)) < creek_half_width(x) * 1.02:
            continue
        if y < -16.5 and abs(x - trail_center_x(y)) < 1.2 and rng.random() < 0.85:
            continue
        z = terrain.sample(x, y) + 0.002
        scl = float(rng.uniform(0.95, 1.75))
        yaw = float(rng.uniform(0, 6.283)); cy_r, sy_r = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy_r, -sy_r, 0], [sy_r, cy_r, 0], [0, 0, 1]], np.float32)
        DP, DN, DU, DI, DC = duff_protos[duff_placed & 1]
        grid_duff.get(x, y).add_chunk(sim_to_yup((DP * scl) @ R.T + np.array([x, y, z], np.float32)), sim_to_yup(DN @ R.T), DU, DI, DC)
        duff_placed += 1

    # 5) OPTIMIZED BOTANICAL & FUNGAL PROTOTYPES BAKED INTO TIGHT 18m SPATIAL BLAS TILES!
    #    Slashes 17,835 separate floor TLAS nodes -> ~115 tight spatial BLAS tiles (155x TLAS speedup!)
    #    with zero loss of 3D botanical detail!
    protos_mem: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {
        k: [] for k in ("fern", "shrub", "riparian", "moss", "wildflower", "mushroom", "twig", "pinecone")
    }

    def bake_into_grid(grid: SpatialMeshGrid, proto: tuple, x: float, y: float, z: float, yaw: float, scl: float) -> None:
        P0, N0, U0, I0, C0 = proto
        cy_y, sy_y = math.cos(yaw), math.sin(yaw)
        # P0 is already Y-up (x, y_up, z_world), so rotate around Y!
        P_out = np.empty_like(P0)
        P_out[:, 0] = (P0[:, 0] * cy_y + P0[:, 2] * sy_y) * scl + x
        P_out[:, 1] = P0[:, 1] * scl + z
        P_out[:, 2] = (-P0[:, 0] * sy_y + P0[:, 2] * cy_y) * scl - y
        N_out = np.empty_like(N0)
        N_out[:, 0] = N0[:, 0] * cy_y + N0[:, 2] * sy_y
        N_out[:, 1] = N0[:, 1]
        N_out[:, 2] = -N0[:, 0] * sy_y + N0[:, 2] * cy_y
        grid.get(x, y).add_chunk(P_out, N_out, U0, I0, C0)

    # 5A) Western Bracken & Crevice Sword Ferns (3 protos: crisp 2-tri lanceolate pinnae -> 75% fewer tris, lush fronds!)
    for fp_idx in range(3):
        fp, fi, fc = [], [], []
        vc = 0
        tint = 0.88 + 0.12 * fp_idx
        is_sword = (fp_idx == 2)
        n_fr = 7 if is_sword else 6
        for k in range(n_fr):
            a = k * (2.0 * math.pi / n_fr) + float(rng.uniform(-0.24, 0.24))
            da, pa = np.array([math.cos(a), math.sin(a), 0.0], np.float32), np.array([-math.sin(a), math.cos(a), 0.0], np.float32)
            fl, fh = float(rng.uniform(0.44, 0.68)), float(rng.uniform(0.24, 0.44 if is_sword else 0.36))
            for pi_i in range(7):
                t0 = 0.15 + 0.120 * pi_i
                pin_len = fl * (0.24 if is_sword else 0.34) * math.sin(t0 * math.pi) * (1.0 - 0.18 * t0)
                stem = da * (fl * t0) + np.array([0.0, 0.0, fh * math.sin(t0 * math.pi * 0.82)], np.float32)
                sf_c = (0.68 + 0.42 * t0) * tint
                for sgn in (-1.0, 1.0):
                    pdir = pa * sgn + da * 0.26 + np.array([0.0, 0.0, -0.10], np.float32); pdir /= max(float(np.linalg.norm(pdir)), 1e-6)
                    plat = np.cross(np.array([0.0, 0.0, 1.0], np.float32), pdir); plat /= max(float(np.linalg.norm(plat)), 1e-6)
                    pw = max(0.018, pin_len * (0.26 if is_sword else 0.34))
                    fp.extend([
                        stem,
                        stem + pdir * (pin_len * 0.42) + plat * pw + np.array([0.0, 0.0, 0.012], np.float32),
                        stem + pdir * pin_len + np.array([0.0, 0.0, -0.014], np.float32),
                        stem + pdir * (pin_len * 0.42) - plat * pw + np.array([0.0, 0.0, 0.012], np.float32),
                    ])
                    fi.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3])
                    cb = [0.022 * sf_c, 0.048 * sf_c, 0.011 * sf_c, 1.0]; ct = [0.056 * sf_c, 0.078 * sf_c, 0.018 * sf_c, 1.0]
                    fc.extend([cb, cb, ct, cb]); vc += 4
        FP = sim_to_yup(np.asarray(fp, np.float32)); FI = np.asarray(fi, np.uint32)
        FN = compute_smooth_normals(FP, FI); FN = np.where(FN[:, 1:2] < 0, -FN, FN)
        protos_mem["fern"].append((FP, FN, np.zeros((len(FP), 2), np.float32), FI, np.asarray(fc, np.float32)))

    # 5B) California Manzanita, Flowering Ceanothus & Hillside Sagebrush Chaparral (3 protos: crisp cupped leaves!)
    for sp_idx in range(3):
        sp_p, sp_i, sp_c = [], [], []
        vc = 0
        tint = 0.88 + 0.12 * sp_idx
        has_blossom = (sp_idx == 2)
        for st_i in range(5):
            s_az = st_i * (2.0 * math.pi / 5.0) + float(rng.uniform(-0.34, 0.34))
            s_len = float(rng.uniform(0.45, 0.76))
            cur = np.array([0.0, 0.0, -0.02], np.float32)
            sdir = np.array([math.cos(s_az) * 0.74, math.sin(s_az) * 0.74, float(rng.uniform(0.44, 0.76))], np.float32); sdir /= max(float(np.linalg.norm(sdir)), 1e-6)
            for seg in range(3):
                nxt = cur + sdir * (s_len / 3.0)
                rf = np.array([1.0, 0.0, 0.0], np.float32) if abs(sdir[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
                bu = np.cross(sdir, rf); bu /= max(float(np.linalg.norm(bu)), 1e-6); bv = np.cross(sdir, bu)
                bb = vc
                for pt, rr in ((cur, 0.009 * (1 - 0.55 * seg / 3.0)), (nxt, 0.009 * (1 - 0.55 * (seg + 1) / 3.0))):
                    for ab in (0.0, 2.0944, 4.1888):
                        sp_p.append(pt + (bu * math.cos(ab) + bv * math.sin(ab)) * rr); sp_c.append([0.068, 0.024, 0.012, 1.0]); vc += 1
                for kb in range(3):
                    kn = (kb + 1) % 3
                    sp_i.extend([bb + kb, bb + kn, bb + 3 + kn, bb + kb, bb + 3 + kn, bb + 3 + kb])
                if seg >= 1:
                    for _ in range(7):
                        tl = float(rng.uniform(0.10, 1.0))
                        lc = cur * (1.0 - tl) + nxt * tl + np.array([rng.normal(0, 0.06), rng.normal(0, 0.06), rng.normal(0, 0.04)], np.float32)
                        la, lp = float(rng.uniform(0, 6.283)), float(rng.uniform(-0.5, 0.68))
                        d1 = np.array([math.cos(la) * math.cos(lp), math.sin(la) * math.cos(lp), math.sin(lp)], np.float32)
                        d2 = np.array([-math.sin(la), math.cos(la), 0.14], np.float32); d2 /= max(float(np.linalg.norm(d2)), 1e-6)
                        dn = np.cross(d1, d2); dn /= max(float(np.linalg.norm(dn)), 1e-6)
                        if dn[2] < 0: dn = -dn
                        is_fl = has_blossom and seg == 2 and rng.random() < 0.38
                        lh = float(rng.uniform(0.030, 0.048)) if not is_fl else float(rng.uniform(0.020, 0.032))
                        wh = lh * 0.60
                        lv = float(rng.uniform(0.76, 1.24)) * tint
                        clf = [0.58, 0.62, 0.72, 1.0] if is_fl else [0.056 * lv, 0.086 * lv, 0.044 * lv, 1.0]
                        clt = [0.74, 0.78, 0.86, 1.0] if is_fl else [0.088 * lv, 0.120 * lv, 0.064 * lv, 1.0]
                        sp_p.extend([lc - d1 * (lh * 0.5), lc + d2 * wh + dn * (lh * 0.12), lc + d1 * (lh * 0.5), lc - d2 * wh + dn * (lh * 0.12)])
                        sp_i.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3])
                        sp_c.extend([clf, clf, clt, clf]); vc += 4
                cur = nxt; sdir = sdir + np.array([rng.normal(0, 0.25), rng.normal(0, 0.25), rng.uniform(-0.12, 0.18)], np.float32); sdir /= max(float(np.linalg.norm(sdir)), 1e-6)
        SP = sim_to_yup(np.asarray(sp_p, np.float32)); SI = np.asarray(sp_i, np.uint32)
        protos_mem["shrub"].append((SP, compute_smooth_normals(SP, SI), np.zeros((len(SP), 2), np.float32), SI, np.asarray(sp_c, np.float32)))

    # 5C) Lush Emerald Riparian Sedges + Giant Creek Horsetails (Equisetum — proto #2!)
    for rp_idx in range(3):
        rp, ri, rc = [], [], []
        vc = 0
        if rp_idx == 2:
            # Iconic Giant Sierra Horsetails (tall jointed emerald reeds lining wet stream rocks!)
            for k in range(14):
                a = k * (2.0 * math.pi / 14.0) + float(rng.uniform(-0.2, 0.2))
                r_o = float(rng.uniform(0.02, 0.18))
                ox, oy = math.cos(a) * r_o, math.sin(a) * r_o
                ht = float(rng.uniform(0.45, 0.88))
                lean_x, lean_y = math.cos(a) * float(rng.uniform(0.03, 0.12)), math.sin(a) * float(rng.uniform(0.03, 0.12))
                bv = vc
                for seg_i, zf in enumerate((0.0, 0.50, 1.0)):
                    rr = 0.0068 * (1.0 - 0.45 * zf)
                    cx_h, cy_h, cz_h = ox + lean_x * zf, oy + lean_y * zf, -0.03 + ht * zf
                    sh = float(rng.uniform(0.84, 1.18))
                    c_node = [0.018 * sh, 0.042 * sh, 0.011 * sh, 1.0] if seg_i == 1 else [0.036 * sh, 0.082 * sh, 0.018 * sh, 1.0]
                    for ang_h in (0.0, 2.0944, 4.1888):
                        rp.append([cx_h + math.cos(ang_h) * rr, cy_h + math.sin(ang_h) * rr, cz_h]); rc.append(c_node); vc += 1
                for seg_i in range(2):
                    for k_h in range(3):
                        kn_h = (k_h + 1) % 3
                        ri.extend([bv + seg_i * 3 + k_h, bv + seg_i * 3 + kn_h, bv + (seg_i + 1) * 3 + kn_h, bv + seg_i * 3 + k_h, bv + (seg_i + 1) * 3 + kn_h, bv + (seg_i + 1) * 3 + k_h])
        else:
            hs = 0.88 + 0.22 * rp_idx
            for k in range(20):
                a = k * (2.0 * math.pi / 20.0) + float(rng.uniform(-0.22, 0.22))
                da, pa = np.array([math.cos(a), math.sin(a), 0.0], np.float32), np.array([-math.sin(a), math.cos(a), 0.0], np.float32)
                hb = float(rng.uniform(0.34, 0.72)) * hs; arch = float(rng.uniform(0.24, 0.58)) * hs
                b0 = da * float(rng.uniform(0.01, 0.14)) + np.array([0.0, 0.0, -0.04], np.float32)
                p1 = b0 + da * (arch * 0.30) + np.array([0.0, 0.0, hb * 0.58], np.float32)
                tip = b0 + da * arch + np.array([0.0, 0.0, hb * 0.42], np.float32)
                w0 = float(rng.uniform(0.006, 0.009))
                rp.extend([b0 - pa * w0, b0 + pa * w0, p1 + pa * (w0 * 0.55), p1 - pa * (w0 * 0.55), tip])
                ri.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3, vc + 3, vc + 2, vc + 4])
                sh = float(rng.uniform(0.82, 1.22))
                cb = [0.018 * sh, 0.046 * sh, 0.012 * sh, 1.0]; cm = [0.036 * sh, 0.078 * sh, 0.018 * sh, 1.0]; ct = [0.068 * sh, 0.104 * sh, 0.026 * sh, 1.0]
                rc.extend([cb, cb, cm, cm, ct]); vc += 5
        RP = sim_to_yup(np.asarray(rp, np.float32)); RI = np.asarray(ri, np.uint32)
        protos_mem["riparian"].append((RP, compute_smooth_normals(RP, RI), np.zeros((len(RP), 2), np.float32), RI, np.asarray(rc, np.float32)))

    # 5D) Ultra-Fine Tufted Velvet Forest Moss Mats (3 protos: 40 feathery sprigs -> baked into MicroMid/ForestMoss 68m HW cull!)
    for mp_idx in range(3):
        mp, mi, mc = [], [], []
        vc = 0
        tint_m = 0.88 + 0.12 * mp_idx
        for _ in range(40):
            ang_p = float(rng.uniform(0.0, 6.283))
            r_p = float(rng.uniform(0.0, 0.24)) ** 0.7
            ox, oy = math.cos(ang_p) * r_p, math.sin(ang_p) * r_p
            hm = float(rng.uniform(0.016, 0.040)) * (1.15 - 0.52 * (r_p / 0.24))
            wm = float(rng.uniform(0.0044, 0.0076))
            az = float(rng.uniform(0.0, 6.283)); dx, dy = math.cos(az), math.sin(az)
            px, py = -dy * wm, dx * wm
            lean = float(rng.uniform(0.010, 0.026))
            mp.extend([[ox - px, oy - py, -0.004], [ox + px, oy + py, -0.004], [ox + dx * lean, oy + dy * lean, hm]])
            mi.extend([vc, vc + 1, vc + 2])
            sh = float(rng.uniform(0.76, 1.24)) * tint_m
            cb = [0.020 * sh, 0.048 * sh, 0.012 * sh, 1.0]; ct = [0.048 * sh, 0.088 * sh, 0.020 * sh, 1.0]
            mc.extend([cb, cb, ct]); vc += 3
        MP = sim_to_yup(np.asarray(mp, np.float32)); MI = np.asarray(mi, np.uint32)
        MN = compute_smooth_normals(MP, MI); MN = np.where(MN[:, 1:2] < 0.0, -MN, MN)
        protos_mem["moss"].append((MP, MN, np.zeros((len(MP), 2), np.float32), MI, np.asarray(mc, np.float32)))

    # 5E) Natural Botanically Calibrated 4-Species Sierra Wildflowers (physically plausible linear reflectances — zero neon plastic!)
    wf_specs = [
        ("lupine",     [0.14, 0.08, 0.38], [0.34, 0.22, 0.64], 0.58, True),
        ("paintbrush", [0.44, 0.05, 0.03], [0.66, 0.16, 0.05], 0.44, True),
        ("poppy",      [0.52, 0.22, 0.02], [0.72, 0.40, 0.04], 0.30, False),
        ("monkey",     [0.48, 0.36, 0.04], [0.66, 0.52, 0.08], 0.28, False),
    ]
    for wi, (_, c_lo_f, c_hi_f, h_wf, is_spire) in enumerate(wf_specs):
        wp, wi_l, wc = [], [], []
        vc = 0
        for st_i in range(3):
            ang_s = st_i * (2.0 * math.pi / 3.0) + float(rng.uniform(-0.32, 0.32))
            r_o = float(rng.uniform(0.02, 0.12))
            bx_f, by_f = math.cos(ang_s) * r_o, math.sin(ang_s) * r_o
            hl = h_wf * float(rng.uniform(0.82, 1.24))
            lean = np.array([math.cos(ang_s) * 0.09, math.sin(ang_s) * 0.09, hl], np.float32)
            p0 = np.array([bx_f, by_f, -0.02], np.float32); p1 = p0 + lean
            b_v = vc
            for pt, rr in ((p0, 0.0058), (p1, 0.0030)):
                for a_s in (0.0, 2.0944, 4.1888):
                    wp.append(pt + np.array([math.cos(a_s) * rr, math.sin(a_s) * rr, 0.0], np.float32))
                    wc.append([0.042, 0.095, 0.022, 1.0]); vc += 1
            for ks in range(3):
                kn = (ks + 1) % 3
                wi_l.extend([b_v + ks, b_v + kn, b_v + 3 + kn, b_v + ks, b_v + 3 + kn, b_v + 3 + ks])
            for li_f in range(3):
                la_f = ang_s + li_f * 2.1
                ld = np.array([math.cos(la_f), math.sin(la_f), 0.35], np.float32); ld /= max(float(np.linalg.norm(ld)), 1e-6)
                lp_v = np.array([-math.sin(la_f), math.cos(la_f), 0.0], np.float32) * 0.0085
                b_lf = p0 + lean * 0.22
                wp.extend([b_lf, b_lf + ld * 0.035 + lp_v, b_lf + ld * 0.072, b_lf + ld * 0.035 - lp_v])
                wi_l.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3])
                wc.extend([[0.032, 0.076, 0.018, 1.0]] * 4); vc += 4
            if is_spire:
                for fl_i in range(9):
                    tf = 0.46 + 0.54 * (fl_i / 8.0)
                    az_fl = fl_i * 2.4
                    fc_pt = p0 + lean * tf
                    fd = np.array([math.cos(az_fl), math.sin(az_fl), 0.25], np.float32); fd /= max(float(np.linalg.norm(fd)), 1e-6)
                    fp_v = np.array([-math.sin(az_fl), math.cos(az_fl), 0.0], np.float32) * 0.011
                    sz_fl = 0.028 * (1.15 - 0.48 * (fl_i / 8.0))
                    wp.extend([fc_pt, fc_pt + fd * (sz_fl * 0.5) + fp_v, fc_pt + fd * sz_fl + np.array([0, 0, 0.007], np.float32), fc_pt + fd * (sz_fl * 0.5) - fp_v])
                    wi_l.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3])
                    col_fl = [c_lo_f[c] * (1 - tf) + c_hi_f[c] * tf for c in range(3)] + [1.0]
                    wc.extend([col_fl] * 4); vc += 4
            else:
                for pt_i in range(5):
                    az_p = pt_i * (2.0 * math.pi / 5.0) + st_i
                    pd = np.array([math.cos(az_p) * 0.72, math.sin(az_p) * 0.72, 0.68], np.float32)
                    pp = np.array([-math.sin(az_p), math.cos(az_p), 0.0], np.float32) * 0.011
                    wp.extend([p1, p1 + pd * 0.013 + pp, p1 + pd * 0.024 + np.array([0, 0, 0.009], np.float32), p1 + pd * 0.013 - pp])
                    wi_l.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3])
                    wc.extend([[c_lo_f[0], c_lo_f[1], c_lo_f[2], 1.0], [c_hi_f[0], c_hi_f[1], c_hi_f[2], 1.0], [c_hi_f[0], c_hi_f[1], c_hi_f[2], 1.0], [c_hi_f[0], c_hi_f[1], c_hi_f[2], 1.0]])
                    vc += 4
        WP = sim_to_yup(np.asarray(wp, np.float32)); WI = np.asarray(wi_l, np.uint32)
        protos_mem["wildflower"].append((WP, compute_smooth_normals(WP, WI), np.zeros((len(WP), 2), np.float32), WI, np.asarray(wc, np.float32)))

    # 5F) 4 Natural Yosemite Woodland Fungi (Porcini/Boletus, Buff Russula, Earthy Sierra Chanterelle, Shelf Bracket Conk!)
    mush_specs = [
        ("boletus",     0.050, 0.062, [0.56, 0.50, 0.40], [0.24, 0.12, 0.05], False),
        ("russula",     0.044, 0.072, [0.62, 0.58, 0.50], [0.42, 0.28, 0.16], False),
        ("chanterelle", 0.038, 0.052, [0.58, 0.38, 0.08], [0.64, 0.40, 0.08], False),
        ("conk",        0.090, 0.030, [0.60, 0.54, 0.44], [0.22, 0.11, 0.05], True),
    ]
    for mi_i, (_, cap_r, st_h, col_st, col_cap, is_conk) in enumerate(mush_specs):
        mp, mi_l, mc = [], [], []
        vc = 0
        if is_conk:
            for tier in range(2):
                tr_r = cap_r * (1.0 - 0.30 * tier); z_off = tier * 0.022
                b_v = vc
                mp.append([0.0, 0.0, z_off + 0.015]); mc.append([col_cap[0], col_cap[1], col_cap[2], 1.0])
                n_arc = 9
                for k in range(n_arc):
                    th = -math.pi * 0.5 + math.pi * (k / float(n_arc - 1))
                    mp.append([math.cos(th) * tr_r, math.sin(th) * tr_r, z_off]); mc.append([col_st[0], col_st[1], col_st[2], 1.0])
                for k in range(n_arc - 1):
                    mi_l.extend([b_v, b_v + 1 + k, b_v + 2 + k])
                vc += 1 + n_arc
        else:
            n_s = 7; b_v = vc
            for ring_i, (zz, rr) in enumerate(((-0.01, cap_r * 0.34), (st_h * 0.5, cap_r * 0.25), (st_h, cap_r * 0.28))):
                for k in range(n_s):
                    a = k * (2.0 * math.pi / n_s)
                    mp.append([math.cos(a) * rr, math.sin(a) * rr, zz]); mc.append([col_st[0], col_st[1], col_st[2], 1.0]); vc += 1
            for r_i in range(2):
                for k in range(n_s):
                    kn = (k + 1) % n_s
                    mi_l.extend([b_v + r_i * n_s + k, b_v + r_i * n_s + kn, b_v + (r_i + 1) * n_s + kn, b_v + r_i * n_s + k, b_v + (r_i + 1) * n_s + kn, b_v + (r_i + 1) * n_s + k])
            b_c = vc
            top_z = st_h + (cap_r * 0.12 if mi_i == 2 else cap_r * 0.62)
            mp.append([0.0, 0.0, top_z]); mc.append([col_cap[0], col_cap[1], col_cap[2], 1.0]); vc += 1
            n_cap = 10
            for k in range(n_cap):
                a = k * (2.0 * math.pi / n_cap)
                wavy = (0.012 * math.sin(a * 4.0)) if mi_i == 2 else 0.0
                z_rim = st_h + (cap_r * 0.32 + wavy if mi_i == 2 else -cap_r * 0.08)
                mp.append([math.cos(a) * cap_r, math.sin(a) * cap_r, z_rim]); mc.append([col_cap[0] * 1.15, col_cap[1] * 1.15, col_cap[2] * 1.15, 1.0]); vc += 1
            for k in range(n_cap):
                kn = (k + 1) % n_cap
                mi_l.extend([b_c, b_c + 1 + k, b_c + 1 + kn])
        MP = sim_to_yup(np.asarray(mp, np.float32)); MI = np.asarray(mi_l, np.uint32)
        protos_mem["mushroom"].append((MP, compute_smooth_normals(MP, MI), np.zeros((len(MP), 2), np.float32), MI, np.asarray(mc, np.float32)))

    # 5G) Fallen Forest Twigs (2 protos) + Fallen Ponderosa Pine Cones (1 proto -> Micro/PineCones!)
    for tw_i in range(2):
        tp, ti_l, tc = [], [], []
        vc = 0
        for br_k in range(3):
            ln = float(rng.uniform(0.45, 1.25)); az = float(rng.uniform(0, 6.283))
            cur = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 0.018], np.float32)
            d = np.array([math.cos(az), math.sin(az), 0.0], np.float32)
            for s in range(4):
                nxt = cur + d * (ln / 4.0)
                r0 = (0.018 - 0.004 * tw_i) * (1.0 - 0.62 * s / 4.0); r1 = (0.018 - 0.004 * tw_i) * (1.0 - 0.62 * (s + 1) / 4.0)
                lat = np.array([-d[1], d[0], 0.0], np.float32); up = np.array([0.0, 0.0, 1.0], np.float32)
                b_v = vc
                for pt, rr in ((cur, r0), (nxt, r1)):
                    for a in (0.0, 2.0944, 4.1888):
                        tp.append(pt + (lat * math.cos(a) + up * math.sin(a)) * rr); tc.append([0.14, 0.11, 0.08, 1.0]); vc += 1
                for kb in range(3):
                    kn = (kb + 1) % 3
                    ti_l.extend([b_v + kb, b_v + kn, b_v + 3 + kn, b_v + kb, b_v + 3 + kn, b_v + 3 + kb])
                cur = nxt; d = d + np.array([rng.normal(0, 0.25), rng.normal(0, 0.25), 0.0], np.float32); d /= max(float(np.linalg.norm(d)), 1e-6)
        TP = sim_to_yup(np.asarray(tp, np.float32)); TI = np.asarray(ti_l, np.uint32)
        protos_mem["twig"].append((TP, compute_smooth_normals(TP, TI), np.zeros((len(TP), 2), np.float32), TI, np.asarray(tc, np.float32)))

    # Sculpted Ponderosa Pine Cone (ovoid woody scales, 9cm long)
    pc_p, pc_i, pc_c = [], [], []
    n_pcr, n_pcs = 5, 7
    for ri_p in range(n_pcr):
        tf = ri_p / float(n_pcr - 1)
        r_p = 0.036 * math.sin(max(0.08, tf * math.pi)) ** 0.72
        x_p = (tf - 0.5) * 0.105
        for si_p in range(n_pcs):
            a_p = si_p * (2.0 * math.pi / n_pcs) + ri_p * 0.4
            pc_p.append([x_p, math.cos(a_p) * r_p, 0.028 + math.sin(a_p) * r_p])
            sh = 0.78 + 0.35 * (si_p & 1)
            pc_c.append([0.15 * sh, 0.085 * sh, 0.038 * sh, 1.0])
    for ri_p in range(n_pcr - 1):
        for si_p in range(n_pcs):
            sn_p = (si_p + 1) % n_pcs
            pc_i.extend([ri_p * n_pcs + si_p, ri_p * n_pcs + sn_p, (ri_p + 1) * n_pcs + sn_p, ri_p * n_pcs + si_p, (ri_p + 1) * n_pcs + sn_p, (ri_p + 1) * n_pcs + si_p])
    PCP = sim_to_yup(np.asarray(pc_p, np.float32)); PCI = np.asarray(pc_i, np.uint32)
    protos_mem["pinecone"].append((PCP, compute_smooth_normals(PCP, PCI), np.zeros((len(PCP), 2), np.float32), PCI, np.asarray(pc_c, np.float32)))

    # 6) BAKE ALL ECOLOGICALLY SAMPLED FLOOR FLORA INTO TIGHT 18m SPATIAL BLAS TILES!
    tot_baked = 0
    # A) 2,800 Lush Emerald Riparian Sedges & Giant Horsetails along saturated creek banks!
    sx, sy = eco.importance_sample_xy(eco.fields["cov_riparian"] ** 1.35, 3400, rng, x_lim=(-44.0, 44.0), y_lim=(-28.0, -2.0))
    cnt = 0
    for i in range(len(sx)):
        if cnt >= 2800: break
        x, y = float(sx[i]), float(sy[i])
        dc, hw = abs(y - creek_center_y(x)), creek_half_width(x)
        if dc < hw * 0.88 or abs(x - trail_center_x(y)) < 2.35:
            continue
        # Horsetails (proto 2) hug the wettest inner boulder margin!
        p_i = 2 if (dc < hw * 1.18 and rng.random() < 0.32) else (cnt & 1)
        bake_into_grid(grid_riparian, protos_mem["riparian"][p_i], x, y, terrain.sample(x, y) - 0.015, float(rng.uniform(0, 6.283)), float(rng.uniform(0.68, 1.38)))
        cnt += 1
    tot_baked += cnt

    # B) 2,600 Feathery Velvet Forest Moss Mats (MicroMid/ForestMoss -> 68m HW cull!)
    mx, my = eco.importance_sample_xy(eco.fields["cov_moss"] ** 1.25, 3100, rng, x_lim=(-42.0, 42.0), y_lim=(-28.0, 56.0))
    cnt = 0
    for i in range(len(mx)):
        if cnt >= 2600: break
        x, y = float(mx[i]), float(my[i])
        if abs(y - creek_center_y(x)) < creek_half_width(x) * 0.90 or (-36.0 <= y <= 65.0 and abs(x - trail_center_x(y)) < 1.85):
            continue
        bake_into_grid(grid_moss, protos_mem["moss"][cnt % 3], x, y, terrain.sample(x, y) - 0.008, float(rng.uniform(0, 6.283)), float(rng.uniform(0.84, 1.72)))
        cnt += 1
    tot_baked += cnt

    # C) 2,400 Western Bracken & Wet-Crevice Sword Ferns!
    fx, fy = eco.importance_sample_xy(eco.fields["cov_fern"] ** 1.25, 3000, rng, x_lim=(-46.0, 46.0), y_lim=(-28.0, 62.0))
    cnt = 0
    for i in range(len(fx)):
        if cnt >= 2400: break
        x, y = float(fx[i]), float(fy[i])
        if abs(y - creek_center_y(x)) < creek_half_width(x) * 0.96 or (-38.0 <= y <= 65.0 and abs(x - trail_center_x(y)) < 2.35):
            continue
        if y < -22.0 and -9.0 < x < 9.0:
            continue
        p_i = 2 if (abs(y - creek_center_y(x)) < creek_half_width(x) * 1.9) else (cnt & 1)
        bake_into_grid(grid_fern, protos_mem["fern"][p_i], x, y, terrain.sample(x, y) - 0.015, float(rng.uniform(0, 6.283)), float(rng.uniform(0.68, 1.35)))
        cnt += 1
    tot_baked += cnt

    # D) 1,750 Valley Manzanita/Ceanothus Bushes + 650 Hillside Chaparral Scrub (y = 42..145m -> ZERO bare tan hillside!)
    shx, shy = eco.importance_sample_xy(eco.fields["cov_shrub"] ** 1.25, 2400, rng, x_lim=(-46.0, 46.0), y_lim=(-34.0, 66.0))
    cnt = 0
    for i in range(len(shx)):
        if cnt >= 1750: break
        x, y = float(shx[i]), float(shy[i])
        if abs(y - creek_center_y(x)) < creek_half_width(x) * 1.15 or (-38.0 <= y <= 65.0 and abs(x - trail_center_x(y)) < 2.55):
            continue
        if y < -22.0 and -9.5 < x < 9.5:
            continue
        bake_into_grid(grid_shrub, protos_mem["shrub"][cnt % 3], x, y, terrain.sample(x, y) - 0.015, float(rng.uniform(0, 6.283)), float(rng.uniform(0.76, 1.48)))
        cnt += 1
    for hs_i in range(650):
        hx = float(rng.uniform(-74.0, 74.0)); hy = float(rng.uniform(42.0, 146.0))
        bake_into_grid(grid_shrub, protos_mem["shrub"][hs_i % 3], hx, hy, terrain.sample(hx, hy) - 0.02, float(rng.uniform(0, 6.283)), float(rng.uniform(1.40, 2.55)))
        cnt += 1
    tot_baked += cnt

    # E) 3,000 Tall Multi-Species Wildflowers (Riparian Monkeyflowers + Tall Purple Lupines, Scarlet Paintbrush & Golden Poppies!)
    wfx, wfy = eco.importance_sample_xy(eco.fields["cov_flw_rip"] ** 1.3, 1150, rng, x_lim=(-40.0, 40.0), y_lim=(-24.0, -4.0))
    cnt = 0
    for i in range(len(wfx)):
        if cnt >= 850: break
        x, y = float(wfx[i]), float(wfy[i])
        if abs(y - creek_center_y(x)) < creek_half_width(x) * 0.94 or abs(x - trail_center_x(y)) < 2.3:
            continue
        bake_into_grid(grid_wildflower, protos_mem["wildflower"][3], x, y, terrain.sample(x, y) - 0.010, float(rng.uniform(0, 6.283)), float(rng.uniform(0.84, 1.44)))
        cnt += 1
    wmx, wmy = eco.importance_sample_xy(eco.fields["cov_flw_mdw"] ** 1.35, 2900, rng, x_lim=(-42.0, 42.0), y_lim=(-39.0, 48.0))
    cnt2 = 0
    for i in range(len(wmx)):
        if cnt2 >= 2150: break
        x, y = float(wmx[i]), float(wmy[i])
        if abs(y - creek_center_y(x)) < creek_half_width(x) * 1.05 or (-38.0 <= y <= 65.0 and abs(x - trail_center_x(y)) < 2.0):
            continue
        if (x + 1.5) ** 2 + (y + 30.8) ** 2 < 2.0 ** 2:
            continue
        w_l = eco.sample("soil_W", x, y)
        sp_w = 2 if (w_l < 0.42 and rng.random() < 0.65) else (0 if rng.random() < 0.58 else 1)
        bake_into_grid(grid_wildflower, protos_mem["wildflower"][sp_w], x, y, terrain.sample(x, y) - 0.010, float(rng.uniform(0, 6.283)), float(rng.uniform(0.78, 1.42)))
        cnt2 += 1
    tot_baked += cnt + cnt2

    # F) 1,600 Fallen Twigs (MicroMid/FallenTwigs) + 520 Fallen Ponderosa Pine Cones (Micro/PineCones -> 24m HW cull!)
    tx_s, ty_s = eco.importance_sample_xy(eco.fields["duff_D"] ** 1.2, 2000, rng, x_lim=(-46.0, 46.0), y_lim=(-18.0, 62.0))
    cnt = 0
    for i in range(len(tx_s)):
        if cnt >= 1600: break
        x, y = float(tx_s[i]), float(ty_s[i])
        if abs(y - creek_center_y(x)) < creek_half_width(x) * 1.1 or (-38.0 <= y <= 65.0 and abs(x - trail_center_x(y)) < 2.2):
            continue
        bake_into_grid(grid_twig, protos_mem["twig"][cnt & 1], x, y, terrain.sample(x, y), float(rng.uniform(0, 6.283)), float(rng.uniform(0.72, 1.48)))
        cnt += 1
    px_c, py_c = eco.importance_sample_xy(eco.fields["duff_D"] + 0.10, 650, rng, x_lim=(-30.0, 30.0), y_lim=(-34.0, 32.0))
    cnt_pc = 0
    for i in range(len(px_c)):
        if cnt_pc >= 520: break
        x, y = float(px_c[i]), float(py_c[i])
        if abs(y - creek_center_y(x)) < creek_half_width(x) * 1.05:
            continue
        bake_into_grid(grid_pinecones, protos_mem["pinecone"][0], x, y, terrain.sample(x, y) - 0.004, float(rng.uniform(0, 6.283)), float(rng.uniform(0.80, 1.35)))
        cnt_pc += 1
    tot_baked += cnt + cnt_pc

    # G) ALL EMERGENT 3D MUSHROOMS & SHELF BRACKET CONKS AT EXACT SIMULATED MYCELIUM FRUITING HUBS!
    for mr in data["mushrooms"]:
        mx_i, my_i, mz_i, mscl, myaw, msp = float(mr[0]), float(mr[1]), float(mr[2]), float(mr[3]), float(mr[4]), int(mr[5])
        bake_into_grid(grid_mushroom, protos_mem["mushroom"][min(3, max(0, msp))], mx_i, my_i, mz_i, myaw, mscl * 1.35)
    tot_baked += len(data["mushrooms"])

    print(
        f"  [Spatial-Tiled Ecological Floor] Baked {grass_placed:,} grass clumps, {duff_placed:,} duff mats, "
        f"{tot_baked:,} botanical/fungal plants + hillside chaparral/talus/pebbles/pinecones into tight 18m spatial BLAS tiles (ZERO 18k-node floor TLAS blowup!)"
    )



def build_animated_wildlife_and_pulses(
    mb_hawk: MeshBuilder,
    mb_dragonfly: MeshBuilder,
    mb_butterfly: MeshBuilder,
    mb_pulse_ecto: MeshBuilder,
    mb_pulse_sapro: MeshBuilder,
    base_proto_idx: int,
) -> list[tuple[int, list[float], list[float], float]]:
    """Lightweight animated wildlife (soaring Sierra Red-tailed Hawks, stream Dragonflies, Swallowtail Butterflies)
    and 80 glowing bioluminescent Mycelium Carbon/Nutrient Pulse Orbs driven smoothly in CybrVybe!"""
    # 1) Red-tailed Hawk (1.3m wingspan gliding silhouette)
    hp = sim_to_yup(np.array([
        [0.0, 0.36, 0.0], [-0.10, 0.14, 0.03], [0.10, 0.14, 0.03], [0.0, -0.34, 0.01],
        [-0.68, 0.04, 0.08], [0.68, 0.04, 0.08], [-0.46, -0.14, 0.03], [0.46, -0.14, 0.03],
        [-0.14, -0.38, 0.02], [0.14, -0.38, 0.02],
    ], np.float32))
    hi = np.array([0, 1, 2, 1, 3, 2, 1, 4, 6, 1, 6, 3, 2, 7, 5, 2, 3, 7, 3, 8, 9], dtype=np.uint32)
    hc = np.array([
        [0.18, 0.11, 0.06, 1.0], [0.22, 0.13, 0.07, 1.0], [0.22, 0.13, 0.07, 1.0], [0.36, 0.12, 0.05, 1.0],
        [0.14, 0.09, 0.05, 1.0], [0.14, 0.09, 0.05, 1.0], [0.20, 0.12, 0.06, 1.0], [0.20, 0.12, 0.06, 1.0],
        [0.44, 0.14, 0.05, 1.0], [0.44, 0.14, 0.05, 1.0],
    ], np.float32)
    mb_hawk.add_chunk(hp, compute_smooth_normals(hp, hi), np.zeros((len(hp), 2), np.float32), hi, hc)

    # 2) Iridescent Blue Stream Dragonfly (9cm wingspan)
    dp = sim_to_yup(np.array([
        [0.0, 0.045, 0.0], [0.0, -0.055, 0.0], [-0.008, 0.01, 0.005], [0.008, 0.01, 0.005],
        [-0.052, 0.018, 0.012], [0.052, 0.018, 0.012], [-0.046, -0.010, 0.008], [0.046, -0.010, 0.008],
    ], np.float32))
    di = np.array([0, 2, 3, 2, 1, 3, 2, 4, 6, 3, 7, 5], dtype=np.uint32)
    dc = np.array([
        [0.08, 0.42, 0.85, 1.0], [0.05, 0.34, 0.78, 1.0], [0.08, 0.46, 0.90, 1.0], [0.08, 0.46, 0.90, 1.0],
        [0.58, 0.82, 0.96, 1.0], [0.58, 0.82, 0.96, 1.0], [0.48, 0.76, 0.92, 1.0], [0.48, 0.76, 0.92, 1.0],
    ], np.float32)
    mb_dragonfly.add_chunk(dp, compute_smooth_normals(dp, di), np.zeros((len(dp), 2), np.float32), di, dc)

    # 3) Western Tiger Swallowtail Butterfly (bright Yosemite yellow-gold & black wings!)
    bp = sim_to_yup(np.array([
        [0.0, 0.025, 0.0], [0.0, -0.025, 0.0],
        [-0.048, 0.028, 0.024], [0.048, 0.028, 0.024],
        [-0.036, -0.024, 0.016], [0.036, -0.024, 0.016],
    ], np.float32))
    bi = np.array([0, 2, 4, 0, 4, 1, 0, 5, 3, 0, 1, 5], dtype=np.uint32)
    bc = np.array([
        [0.06, 0.05, 0.04, 1.0], [0.06, 0.05, 0.04, 1.0],
        [0.98, 0.80, 0.10, 1.0], [0.98, 0.80, 0.10, 1.0],
        [0.88, 0.64, 0.06, 1.0], [0.88, 0.64, 0.06, 1.0],
    ], np.float32)
    mb_butterfly.add_chunk(bp, compute_smooth_normals(bp, bi), np.zeros((len(bp), 2), np.float32), bi, bc)

    # 4) Bioluminescent Octahedral Carbon/Nutrient Pulse Orbs (for X-Ray flow animation!)
    oct_p = np.array([[0, 0.075, 0], [0, -0.075, 0], [0.075, 0, 0], [-0.075, 0, 0], [0, 0, 0.075], [0, 0, -0.075]], np.float32)
    oct_i = np.array([0, 4, 2, 0, 2, 5, 0, 5, 3, 0, 3, 4, 1, 2, 4, 1, 5, 2, 1, 3, 5, 1, 4, 3], dtype=np.uint32)
    oct_n = compute_smooth_normals(oct_p, oct_i)
    oct_u = np.zeros((6, 2), np.float32)
    mb_pulse_ecto.add_chunk(oct_p, oct_n, oct_u, oct_i, np.tile(np.array([0.16, 0.94, 1.0, 1.0], np.float32), (6, 1)))
    mb_pulse_sapro.add_chunk(oct_p, oct_n, oct_u, oct_i, np.tile(np.array([1.0, 0.62, 0.12, 1.0], np.float32), (6, 1)))

    nodes = []
    # 2 Red-tailed Hawks soaring high over the valley & granite cliffs
    for hi_i in range(2):
        nodes.append((base_proto_idx + 0, [float(-12 + 24 * hi_i), 36.0 + 8.0 * hi_i, -25.0], [0.0, 0.0, 0.0, 1.0], 1.15))
    # 14 Dragonflies hovering over the alpine creek
    for di_i in range(14):
        x_d = -18.0 + di_i * 2.8
        nodes.append((base_proto_idx + 1, [x_d, 0.55, -creek_center_y(x_d)], [0.0, 0.0, 0.0, 1.0], 1.25))
    # 18 Swallowtail Butterflies fluttering over sunny meadow wildflowers
    for bi_i in range(18):
        ang_b = bi_i * 0.9
        nodes.append((base_proto_idx + 2, [math.cos(ang_b) * 14.0, 1.15, 20.0 + math.sin(ang_b) * 10.0], [0.0, 0.0, 0.0, 1.0], 1.35))
    # 40 Ectomycorrhizal Carbon Pulse Orbs + 40 Saprotrophic Nutrient Pulse Orbs (hidden until [M] X-Ray!)
    for pi_i in range(40):
        nodes.append((base_proto_idx + 3, [0.0, -3.0, 0.0], [0.0, 0.0, 0.0, 1.0], 1.0))
    for pi_i in range(40):
        nodes.append((base_proto_idx + 4, [0.0, -3.0, 0.0], [0.0, 0.0, 0.0, 1.0], 1.0))
    return nodes
