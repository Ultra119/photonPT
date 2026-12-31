"""Inspect live Entity Triangle Grid SSBO (bufferObject.9 tail) & Blocklight SIGMA state."""

import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from viewfinder_benchmark import Viewfinder


def unpack_uints(res: dict) -> list[int]:
    if "u32" in res and isinstance(res["u32"], list):
        return [int(x) for x in res["u32"]]
    preview = res.get("preview") or res.get("data") or {}
    if isinstance(preview, dict):
        for key in ("u32", "uint32", "words"):
            if key in preview and isinstance(preview[key], list):
                return [int(x) for x in preview[key]]
    hex_str = res.get("hex") or (preview.get("hex") if isinstance(preview, dict) else None)
    if isinstance(hex_str, str):
        raw = bytes.fromhex(hex_str.replace(" ", ""))
        return list(struct.unpack(f"<{len(raw) // 4}I", raw))
    b64 = res.get("base64")
    if isinstance(b64, str):
        import base64
        raw = base64.b64decode(b64)
        return list(struct.unpack(f"<{len(raw) // 4}I", raw))
    raise RuntimeError(f"Unrecognized inspect_ssbo payload keys: {list(res.keys())}")


def inspect_sigma(vf: Viewfinder) -> None:
    import numpy as np
    st = vf.tool("get_render_settings")
    w = int(st.get("width") or st.get("renderWidth") or 1920)
    h = int(st.get("height") or st.get("renderHeight") or 1006)
    status = vf.tool("get_mcp_status")
    print(f"Render size guess: {w}x{h}, status keys: {list(status.keys())}")
    # Dump a horizontal strip near center-bottom (y = h // 2 and y = h // 4 in GL coords)
    res = vf.tool("dump_ssbo", index=2)
    path_str = res.get("path") or res.get("file") or res.get("outputPath") or res.get("binPath")
    if not path_str:
        raise RuntimeError(f"dump_ssbo returned keys={list(res.keys())}: {res}")
    p = Path(path_str)
    raw = p.read_bytes()
    n_uvec2 = len(raw) // 8
    n_px = n_uvec2 // 10
    print(f"bufferObject.2: {len(raw)} bytes, n_px={n_px} (expected 1920x1006={1920*1006})")
    arr = np.frombuffer(raw, dtype=np.uint32).reshape(-1, 2)
    for bank in (0, 1):
        base = (6 + bank * 2) * n_px
        slots = arr[base:base + 2 * n_px].reshape(n_px, 2, 2)
        s0 = slots[:, 0, :]  # uvec2(rg_fp16, bf_fp16)
        s1 = slots[:, 1, :]  # uvec2(stats, dir)
        stats = s1[:, 0]
        valid = ((stats >> 24) & 1) != 0
        age = ((stats >> 8) & 255) * 0.1
        sig_rel = (stats & 255) * (2.0 / 255.0)
        pen = ((stats >> 16) & 255) * (2.5 / 255.0)
        f16 = s0.view(np.float16).reshape(n_px, 4).astype(np.float32)
        luma = 0.2627 * f16[:, 0] + 0.6780 * f16[:, 1] + 0.0593 * f16[:, 2]
        fast_l = f16[:, 3]
        lit = valid & (luma > 1e-3)
        cnt = int(np.sum(lit))
        print(f"--- Bank {bank}: valid={int(np.sum(valid))}, shadow_px(luma>1e-3)={cnt} ---")
        if cnt > 0:
            print(
                f"  luma:    p10={np.percentile(luma[lit],10):.3f} p50={np.percentile(luma[lit],50):.3f} p90={np.percentile(luma[lit],90):.3f} max={np.max(luma[lit]):.3f}\n"
                f"  fast_l:  p50={np.percentile(fast_l[lit],50):.3f}\n"
                f"  age:     min={np.min(age[lit]):.1f} p10={np.percentile(age[lit],10):.1f} p50={np.percentile(age[lit],50):.1f} p90={np.percentile(age[lit],90):.1f} max={np.max(age[lit]):.1f}\n"
                f"  sig_rel: p10={np.percentile(sig_rel[lit],10):.3f} p50={np.percentile(sig_rel[lit],50):.3f} p90={np.percentile(sig_rel[lit],90):.3f}\n"
                f"  pen_m:   p10={np.percentile(pen[lit],10):.3f} p50={np.percentile(pen[lit],50):.3f} p90={np.percentile(pen[lit],90):.3f}"
            )
            # Check bank's output slot (in opposite bank slot1)
            opp_base = (6 + (1 - bank) * 2) * n_px
            opp_slots = arr[opp_base:opp_base + 2 * n_px].reshape(n_px, 2, 2)
            out_f16 = opp_slots[:, 1, :].view(np.float16).reshape(n_px, 4).astype(np.float32)
            out_luma = 0.2627 * out_f16[:, 0] + 0.6780 * out_f16[:, 1] + 0.0593 * out_f16[:, 2]
            print(
                f"  opp.out: p10={np.percentile(out_luma[lit],10):.3f} p50={np.percentile(out_luma[lit],50):.3f} p90={np.percentile(out_luma[lit],90):.3f} max={np.max(out_luma[lit]):.3f}"
            )
            # Also check shared guide linear_z in Region [0..4*N)
            g_base = bank * 2 * n_px
            g_slots = arr[g_base:g_base + 2 * n_px].reshape(n_px, 2, 2)
            g_z = (g_slots[:, 1, 1] & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
            print(f"  guide_z: nonzero_in_shadow={int(np.sum(g_z[lit] > 0.0))}/{cnt}, p50={np.percentile(g_z[lit], 50):.2f}")
            if int(np.sum(valid)) > n_px // 2:
                fol_hint = ((stats >> 26) & 1) != 0
                has_sig = valid & ((luma > 1e-4) | (fast_l > 1e-4) | (pen > 1e-3))
                scale_y = np.maximum(np.maximum(luma, fast_l), 0.01)
                sig_abs = sig_rel * scale_y
                sig_th = np.where(age >= 14.0, 0.08, np.where(age <= 6.0, 0.03, 0.03 + 0.05 * (age - 6.0) / 8.0))
                need_sig = has_sig & (g_z > 0.0) & (sig_rel >= sig_th) & (sig_abs >= 0.001)
                need_pen = has_sig & (g_z > 0.0) & (pen > 0.01)
                need_age = has_sig & (g_z > 0.0) & (age < 5.0)
                need_any = need_sig | need_pen | need_age
                flat_sig = need_sig & (~need_pen) & (~need_age)
                print(
                    f"  filter_occ: has_sig={100*np.mean(has_sig):.1f}% need_any={100*np.mean(need_any):.1f}% "
                    f"(pen={100*np.mean(need_pen):.1f}%, flat_sig_only={100*np.mean(flat_sig):.1f}%, age<5={100*np.mean(need_age):.1f}%), "
                    f"fol_hint={100*np.mean(has_sig & fol_hint):.1f}%"
                )
                L2 = luma.reshape(h, w)
                O2 = out_luma.reshape(h, w)
                A2 = age.reshape(h, w)
                S2 = sig_rel.reshape(h, w)
                P2 = pen.reshape(h, w)
                for label, y0, x0 in (("bottom-leg(y=120)", 120, 960), ("mid-leg(y=300)", 300, 960), ("torso(y=500)", 500, 960)):
                    pl = L2[y0:y0+32, x0:x0+32]
                    po = O2[y0:y0+32, x0:x0+32]
                    pa = A2[y0:y0+32, x0:x0+32]
                    ps = S2[y0:y0+32, x0:x0+32]
                    pp = P2[y0:y0+32, x0:x0+32]
                    print(
                        f"  patch {label}: hist_mean={np.mean(pl):.3f} hist_std={np.std(pl):.3f} "
                        f"out_mean={np.mean(po):.3f} out_std={np.std(po):.3f} "
                        f"age_med={np.median(pa):.1f} sig_med={np.median(ps):.3f} pen_med={np.median(pp):.3f}"
                    )


def inspect_di(vf: Viewfinder) -> None:
    import numpy as np
    res = vf.tool("dump_ssbo", index=3)
    path_str = res.get("path") or res.get("file") or res.get("outputPath") or res.get("binPath")
    raw = Path(path_str).read_bytes()
    n_uvec4 = len(raw) // 16
    half_n = n_uvec4 // 2
    w_gi, h_gi = 960, 503
    print(f"bufferObject.3: {len(raw)} bytes, half_n={half_n} (960x503={w_gi*h_gi})")
    arr = np.frombuffer(raw, dtype=np.uint32).reshape(2, h_gi, w_gi, 4)
    for bank in (0, 1):
        full_r0 = arr[bank, :, :, 0]
        full_val = (full_r0 >> 31) != 0
        full_cells = np.where(full_val, full_r0 & 0x0FFFFFFF, 0)
        # Count unique valid emitters in each 2x2 half-res stencil and 4x2 (8x4 full-res wave) tile
        c00 = full_cells[:-1, :-1]; c10 = full_cells[:-1, 1:]
        c01 = full_cells[1:, :-1];  c11 = full_cells[1:, 1:]
        any_v = (c00 | c10 | c01 | c11) != 0
        n1 = (c00 != 0).astype(np.int32)
        n2 = ((c10 != 0) & (c10 != c00)).astype(np.int32)
        n3 = ((c01 != 0) & (c01 != c00) & (c01 != c10)).astype(np.int32)
        n4 = ((c11 != 0) & (c11 != c00) & (c11 != c10) & (c11 != c01)).astype(np.int32)
        cnt2x2 = n1 + n2 + n3 + n4
        if np.any(any_v):
            hist = [int(np.sum(cnt2x2[any_v] == k)) for k in (1, 2, 3, 4)]
            tot = int(np.sum(any_v))
            print(f"Bank {bank} whole-screen 2x2 lit={tot}: 1em={hist[0]/tot*100:.1f}% 2em={hist[1]/tot*100:.1f}% 3em={hist[2]/tot*100:.1f}% 4em={hist[3]/tot*100:.1f}%")
            # Also check 4x2 half-res tiles (= 8x4 full-res Wave32!)
            th, tw = (h_gi // 2) * 2, (w_gi // 4) * 4
            tiles = full_cells[:th, :tw].reshape(th // 2, 2, tw // 4, 4).transpose(0, 2, 1, 3).reshape(-1, 8)
            t_lit = np.any(tiles != 0, axis=1)
            t_uniq = [len(set(row[row != 0].tolist())) for row in tiles[t_lit]]
            if t_uniq:
                tu = np.array(t_uniq)
                print(f"  Wave32 8x4 tiles lit={len(tu)}: 1em={np.mean(tu==1)*100:.1f}% 2em={np.mean(tu==2)*100:.1f}% 3em={np.mean(tu==3)*100:.1f}% 4+em={np.mean(tu>=4)*100:.1f}% max={tu.max()}")
        patch = arr[bank, 60:76, 480:496, :]  # corresponds to y=120..152, x=960..992
        r0 = patch[:, :, 0]
        valid = (r0 >> 31) != 0
        cells = r0[valid] & 0x0FFFFFFF
        uniq, cnts = np.unique(cells, return_counts=True)
        W = patch[:, :, 2].view(np.float32)
        pdf = patch[:, :, 3].view(np.float32)
        lum = (W * pdf)[valid]
        top = sorted(zip(cnts.tolist(), uniq.tolist()), reverse=True)[:6]
        top_str = ", ".join(
            f"({c & 1023},{(c>>10)&255},{(c>>18)&1023}):{n}" for n, c in top
        )
        print(
            f"Bank {bank} bottom-leg 16x16 GI patch: valid={int(np.sum(valid))}/256, "
            f"unique_emitters={len(uniq)}, top=[{top_str}]"
        )
        # Detect 4-slot packed bank (slot 1 has bit 31 set on >5% of lit pixels)
        slot1_rate = float(np.mean((arr[bank, :, :, 1] >> 31) != 0))
        if slot1_rate > 0.05:
            ns, many, avg_y = _unpack_4slot_avg_y(patch)
            p_lit = ns > 0
            print(
                f"Bank {bank} [4-slot packed] 16x16 patch: lit={int(np.sum(p_lit))}/256 "
                f"slots p50={np.median(ns[p_lit]) if np.any(p_lit) else 0:.0f} "
                f"many={100*np.mean(many[p_lit]) if np.any(p_lit) else 0:.1f}% "
                f"avg_y: mean={np.mean(avg_y[p_lit]) if np.any(p_lit) else 0:.4f} "
                f"std={np.std(avg_y[p_lit]) if np.any(p_lit) else 0:.4f}"
            )
        elif len(lum) > 0:
            print(
                f"  W*pdf: mean={np.mean(lum):.4f} std={np.std(lum):.4f} "
                f"p10={np.percentile(lum,10):.4f} p50={np.percentile(lum,50):.4f} p90={np.percentile(lum,90):.4f}"
            )


def inspect_grid(vf: Viewfinder) -> None:
    import numpy as np
    res = vf.tool("dump_ssbo", index=9)
    path_str = res.get("path") or res.get("file") or res.get("outputPath") or res.get("binPath")
    raw = Path(path_str).read_bytes()
    u32 = np.frombuffer(raw, dtype=np.uint32)
    off = 512
    hdr = u32[off:off+16]; off += 16
    brick_occ = u32[off:off+28]; off += 28
    q_aabb = u32[off:off+24]; off += 24
    occ = u32[off:off+1728]; off += 1728
    counts = u32[off:off+55296]; off += 55296
    offsets = u32[off:off+55296]; off += 55296
    cursors = u32[off:off+55296]; off += 55296
    caabb = u32[off:off+55296]; off += 55296
    cnts = offsets >> 16
    nonempty = np.where(cnts > 0)[0]
    brick_bits = sum(bin(int(w)).count("1") for w in brick_occ)
    occ_bits = sum(bin(int(w)).count("1") for w in occ)
    print(f"active_tris={hdr[2]} ref_cursor={hdr[3]} brick_bits={brick_bits}/864 occ_cells={occ_bits}/55296 nonempty_offsets={len(nonempty)}")
    if len(nonempty) > 0:
        top_idx = nonempty[np.argsort(-cnts[nonempty])[:15]]
        print(f"  cell tri counts: min={cnts[nonempty].min()} med={int(np.median(cnts[nonempty]))} p90={int(np.percentile(cnts[nonempty], 90))} max={cnts[nonempty].max()}")
        for ci in top_idx:
            cx = int(ci % 48); cyz = int(ci // 48); cz = cyz % 48; cy = cyz // 48
            ab = int(caabb[ci])
            lo = (ab & 15, (ab >> 4) & 15, (ab >> 8) & 15)
            hi = (((ab >> 12) & 15) + 1, ((ab >> 16) & 15) + 1, ((ab >> 20) & 15) + 1)
            print(f"    cell({cx:2d},{cy:2d},{cz:2d}): cnt={int(cnts[ci]):3d} sub_aabb={lo}..{hi}")
    # Inspect captured triangles stats
    refs = u32[off:off+65536]; off += 65536
    n_tri = int(hdr[2])
    if n_tri > 0:
        tris = u32[off:off + n_tri * 12].reshape(n_tri, 12)
        v0 = tris[:, 0:3].view(np.float32)
        e1 = tris[:, 4:7].view(np.float32)
        e2 = tris[:, 8:11].view(np.float32)
        meta0 = tris[:, 3]
        mask16 = meta0 & 0xFFFF
        alpha = (meta0 >> 16) & 0xFF
        flags = meta0 >> 24
        ids = tris[:, 11]
        areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        uniq_ids, id_cnts = np.unique(ids, return_counts=True)
        print(f"  tris={n_tri}: full_mask={int(np.sum(mask16==0xFFFF))} cutout={int(np.sum(mask16!=0xFFFF))} trans={int(np.sum((flags&1)!=0))} be={int(np.sum((flags&2)!=0))}")
        print(f"  areas: min={areas.min():.5f} p10={np.percentile(areas,10):.4f} p50={np.percentile(areas,50):.4f} max={areas.max():.4f} (<0.005: {int(np.sum(areas<0.005))})")
        print(f"  entityIds: {list(zip(uniq_ids.tolist(), id_cnts.tolist()))}")
        # Check how many triangles form rectangular quads with the adjacent triangle (v0_i + e1_i + e2_i == v0_j)
        # Check unique plane normals / coplanar pairs
        normals = np.cross(e1, e2)
        nlen = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(nlen, 1e-8)
        coplanar_adj = 0
        for i in range(0, n_tri - 1, 2):
            if abs(np.dot(normals[i], normals[i+1])) > 0.999 and abs(np.dot(v0[i+1] - v0[i], normals[i])) < 1e-3:
                coplanar_adj += 1
        print(f"  adjacent coplanar pairs (quads): {coplanar_adj}/{n_tri // 2}")


def inspect_holes(vf: Viewfinder) -> None:
    import numpy as np
    res2 = vf.tool("dump_ssbo", index=2)
    path2 = res2.get("path") or res2.get("file") or res2.get("outputPath") or res2.get("binPath")
    raw2 = Path(path2).read_bytes()
    arr2 = np.frombuffer(raw2, dtype=np.uint32).reshape(-1, 2)
    n_px = arr2.shape[0] // 10
    w, h = 1920, n_px // 1920

    res3 = vf.tool("dump_ssbo", index=3)
    path3 = res3.get("path") or res3.get("file") or res3.get("outputPath") or res3.get("binPath")
    raw3 = Path(path3).read_bytes()
    hw, hh = w // 2, h // 2
    arr3 = np.frombuffer(raw3, dtype=np.uint32).reshape(2, hh, hw, 4)

    # Pick the active history bank (the one with >50% valid pixels).
    active_bank = 0
    for b in (0, 1):
        base = (6 + b * 2) * n_px
        stats = arr2[base:base + 2 * n_px].reshape(n_px, 2, 2)[:, 1, 0]
        if int(np.sum(((stats >> 24) & 1) != 0)) > n_px // 2:
            active_bank = b
            break

    base = (6 + active_bank * 2) * n_px
    slots = arr2[base:base + 2 * n_px].reshape(h, w, 2, 2)
    f16 = slots[:, :, 0, :].view(np.float16).reshape(h, w, 4).astype(np.float32)
    hist_l = 0.2627 * f16[:, :, 0] + 0.6780 * f16[:, :, 1] + 0.0593 * f16[:, :, 2]
    stats = slots[:, :, 1, 0]
    valid = ((stats >> 24) & 1) != 0
    age = ((stats >> 8) & 255) * 0.1
    sig_rel = (stats & 255) * (2.0 / 255.0)
    pen = ((stats >> 16) & 255) * (2.5 / 255.0)

    opp_base = (6 + (1 - active_bank) * 2) * n_px
    opp_slots = arr2[opp_base:opp_base + 2 * n_px].reshape(h, w, 2, 2)
    out_f16 = opp_slots[:, :, 1, :].view(np.float16).reshape(h, w, 4).astype(np.float32)
    out_l = 0.2627 * out_f16[:, :, 0] + 0.6780 * out_f16[:, :, 1] + 0.0593 * out_f16[:, :, 2]

    g_base = active_bank * 2 * n_px
    g_slots = arr2[g_base:g_base + 2 * n_px].reshape(h, w, 2, 2)
    g_z = (g_slots[:, :, 1, 1] & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)

    # Detect sharp dark dips on coplanar lit surfaces: valid pixel where
    # 4-way neighbors at +/-2px have similar depth (|dz| < 0.05*z) and bright
    # output (> 0.015), while center output is much darker (< 0.25 * nb_min).
    nb_up = out_l[:-4, 2:-2]
    nb_dn = out_l[4:, 2:-2]
    nb_lt = out_l[2:-2, :-4]
    nb_rt = out_l[2:-2, 4:]
    z_c = g_z[2:-2, 2:-2]
    z_tol = np.maximum(0.08, 0.05 * z_c)
    coplanar = (
        valid[2:-2, 2:-2] & (z_c > 0.0)
        & (np.abs(g_z[:-4, 2:-2] - z_c) < z_tol)
        & (np.abs(g_z[4:, 2:-2] - z_c) < z_tol)
        & (np.abs(g_z[2:-2, :-4] - z_c) < z_tol)
        & (np.abs(g_z[2:-2, 4:] - z_c) < z_tol)
    )
    nb_med = np.median(np.stack([nb_up, nb_dn, nb_lt, nb_rt], axis=0), axis=0)
    c_out = out_l[2:-2, 2:-2]
    c_hist = hist_l[2:-2, 2:-2]
    # Sharp black speckle: coplanar neighbors lit (>0.01), center drops >60%
    speckle = coplanar & (nb_med > 0.01) & (c_out < 0.35 * nb_med)
    # Also check high-frequency sharp drops in 1px (1px black noise / salt-and-pepper)
    nb1_med = np.median(np.stack([
        out_l[1:-3, 2:-2], out_l[3:-1, 2:-2], out_l[2:-2, 1:-3], out_l[2:-2, 3:-1]
    ], axis=0), axis=0)
    speckle1 = coplanar & (nb1_med > 0.01) & (c_out < 0.50 * nb1_med)
    # Also check dark patches (out_l < 0.002) that have coplanar lit pixels at +/-6px
    nb6_max = np.maximum.reduce([
        out_l[:-12, 6:-6], out_l[12:, 6:-6], out_l[6:-6, :-12], out_l[6:-6, 12:]
    ])
    z6 = g_z[6:-6, 6:-6]
    z6_tol = np.maximum(0.15, 0.08 * z6)
    cop6 = (
        valid[6:-6, 6:-6] & (z6 > 0.0)
        & (np.abs(g_z[:-12, 6:-6] - z6) < z6_tol)
        & (np.abs(g_z[12:, 6:-6] - z6) < z6_tol)
        & (np.abs(g_z[6:-6, :-12] - z6) < z6_tol)
        & (np.abs(g_z[6:-6, 12:] - z6) < z6_tol)
    )
    hole6 = cop6 & (nb6_max > 0.015) & (out_l[6:-6, 6:-6] < 0.002)

    print(f"Active bank={active_bank} ({w}x{h})")
    print(f"  2px sharp dark speckles (<0.35*nb_med): {int(np.sum(speckle))}")
    print(f"  1px sharp dark speckles (<0.50*nb_med): {int(np.sum(speckle1))}")
    print(f"  6px black holes (<0.002 near >0.015):   {int(np.sum(hole6))}")

    for label, mask, pad in (("2px-speckle", speckle, 2), ("1px-speckle", speckle1, 2), ("6px-hole", hole6, 6)):
        ys, xs = np.where(mask)
        if len(ys) == 0:
            continue
        ys += pad; xs += pad
        zs = g_z[ys, xs]
        print(f"  [{label}] n={len(ys)} z: p10={np.percentile(zs,10):.1f} p50={np.percentile(zs,50):.1f} p90={np.percentile(zs,90):.1f}")
        # Sample 8 points across depth range
        order = np.argsort(zs)
        picks = order[np.linspace(0, len(order) - 1, min(8, len(order)), dtype=int)]
        for idx in picks:
            y, x = int(ys[idx]), int(xs[idx])
            hy, hx = min(y // 2, hh - 1), min(x // 2, hw - 1)
            di_c = arr3[active_bank, hy, hx, 0]
            di_d = arr3[1 - active_bank, hy, hx, 0]
            # Count valid in 3x3 half-res around (hx,hy) in both banks
            y0, y1 = max(0, hy - 1), min(hh, hy + 2)
            x0, x1 = max(0, hx - 1), min(hw, hx + 2)
            vc = int(np.sum((arr3[active_bank, y0:y1, x0:x1, 0] >> 31) != 0))
            vd = int(np.sum((arr3[1 - active_bank, y0:y1, x0:x1, 0] >> 31) != 0))
            print(
                f"    ({x:4d},{y:4d}) z={g_z[y,x]:5.1f} hist={hist_l[y,x]:.4f} out={out_l[y,x]:.4f} "
                f"age={age[y,x]:4.1f} sig={sig_rel[y,x]:.2f} pen={pen[y,x]:.2f} "
                f"di_c={'V' if (di_c>>31) else '0'}({vc}/9) di_d={'V' if (di_d>>31) else '0'}({vd}/9)"
            )


def _unpack_4slot_avg_y(u: "object") -> "tuple[object, object, object]":
    import numpy as np
    many = ((u[..., 0] >> 28) & 1) != 0
    q = (
        ((u[..., 0] >> 29) & 3)
        | (((u[..., 1] >> 28) & 7) << 2)
        | (((u[..., 2] >> 28) & 7) << 5)
        | (((u[..., 3] >> 28) & 7) << 8)
    )
    avg_y = np.where(q > 0, np.exp2(q.astype(np.float32) * (1.0 / 68.0) - 13.287712), 0.0)
    n_slots = ((u[..., 0] >> 31) + (u[..., 1] >> 31) + (u[..., 2] >> 31) + (u[..., 3] >> 31)).astype(np.int32)
    return n_slots, many, avg_y


def inspect_mottle(vf: Viewfinder) -> None:
    import numpy as np
    from scipy.ndimage import uniform_filter

    res2 = vf.tool("dump_ssbo", index=2)
    path2 = res2.get("path") or res2.get("file") or res2.get("outputPath") or res2.get("binPath")
    raw2 = Path(path2).read_bytes()
    arr2 = np.frombuffer(raw2, dtype=np.uint32).reshape(-1, 2)
    n_px = arr2.shape[0] // 10
    w, h = 1920, n_px // 1920

    res3 = vf.tool("dump_ssbo", index=3)
    path3 = res3.get("path") or res3.get("file") or res3.get("outputPath") or res3.get("binPath")
    raw3 = Path(path3).read_bytes()
    hw, hh = w // 2, h // 2
    arr3 = np.frombuffer(raw3, dtype=np.uint32).reshape(2, hh, hw, 4)

    active_bank = 0
    for b in (0, 1):
        base = (6 + b * 2) * n_px
        stats = arr2[base:base + 2 * n_px].reshape(n_px, 2, 2)[:, 1, 0]
        if int(np.sum(((stats >> 24) & 1) != 0)) > n_px // 2:
            active_bank = b
            break

    base = (6 + active_bank * 2) * n_px
    slots = arr2[base:base + 2 * n_px].reshape(h, w, 2, 2)
    f16 = slots[:, :, 0, :].view(np.float16).reshape(h, w, 4).astype(np.float32)
    hist_l = 0.2627 * f16[:, :, 0] + 0.6780 * f16[:, :, 1] + 0.0593 * f16[:, :, 2]
    stats = slots[:, :, 1, 0]
    valid = ((stats >> 24) & 1) != 0
    age = ((stats >> 8) & 255) * 0.1
    sig_rel = (stats & 255) * (2.0 / 255.0)
    pen = ((stats >> 16) & 255) * (2.5 / 255.0)
    sclr = ((stats >> 27) & 1) != 0

    opp_base = (6 + (1 - active_bank) * 2) * n_px
    opp_slots = arr2[opp_base:opp_base + 2 * n_px].reshape(h, w, 2, 2)
    out_f16 = opp_slots[:, :, 1, :].view(np.float16).reshape(h, w, 4).astype(np.float32)
    out_l = 0.2627 * out_f16[:, :, 0] + 0.6780 * out_f16[:, :, 1] + 0.0593 * out_f16[:, :, 2]

    g_base = active_bank * 2 * n_px
    g_slots = arr2[g_base:g_base + 2 * n_px].reshape(h, w, 2, 2)
    g_z = (g_slots[:, :, 1, 1] & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)

    # Analyze flat dirt path ROI: x=[600..1500), y=[20..500)
    y0, y1, x0, x1 = 20, 500, 600, 1500
    roi_o = out_l[y0:y1, x0:x1]
    roi_h = hist_l[y0:y1, x0:x1]
    roi_z = g_z[y0:y1, x0:x1]
    blur5 = uniform_filter(roi_o, size=5)
    blur15 = uniform_filter(roi_o, size=15)
    blur41 = uniform_filter(roi_o, size=41)
    rel5 = (roi_o - blur5) / np.maximum(blur5, 1e-4)
    rel15 = (roi_o - blur15) / np.maximum(blur15, 1e-4)
    rel41 = (roi_o - blur41) / np.maximum(blur41, 1e-4)
    h_rel15 = (roi_h - uniform_filter(roi_h, size=15)) / np.maximum(uniform_filter(roi_h, size=15), 1e-4)

    print(f"=== Dirt-path ROI x=[{x0}..{x1}), y=[{y0}..{y1}) (active_bank={active_bank}) ===")
    print(f"  z: p10={np.percentile(roi_z,10):.2f} p50={np.percentile(roi_z,50):.2f} p90={np.percentile(roi_z,90):.2f}")
    print(f"  out_l: mean={np.mean(roi_o):.4f} std={np.std(roi_o):.4f} p10={np.percentile(roi_o,10):.4f} p50={np.percentile(roi_o,50):.4f} p90={np.percentile(roi_o,90):.4f}")
    for name, r in (("out rel5 ", rel5), ("out rel15", rel15), ("out rel41", rel41), ("his rel15", h_rel15)):
        print(
            f"  {name}: std={np.std(r):.4f} p01={np.percentile(r,1):+.4f} p05={np.percentile(r,5):+.4f} "
            f"p95={np.percentile(r,95):+.4f} p99={np.percentile(r,99):+.4f} "
            f"<-5%:{int(np.sum(r<-0.05))} <-10%:{int(np.sum(r<-0.10))} <-20%:{int(np.sum(r<-0.20))}"
        )

    # Check 4-slot DI bank (1-active_bank) in same ROI
    di4 = arr3[1 - active_bank, y0 // 2:y1 // 2, x0 // 2:x1 // 2, :]
    ns, many, avg_y = _unpack_4slot_avg_y(di4)
    ay_blur15 = uniform_filter(avg_y, size=15)
    ay_rel15 = (avg_y - ay_blur15) / np.maximum(ay_blur15, 1e-4)
    print(
        f"  4slot DI (bank {1-active_bank}): slots p10={np.percentile(ns,10):.0f} p50={np.percentile(ns,50):.0f} "
        f"many={100*np.mean(many):.1f}% avg_y mean={np.mean(avg_y):.4f} std={np.std(avg_y):.4f} "
        f"ay_rel15 std={np.std(ay_rel15):.4f} p01={np.percentile(ay_rel15,1):+.4f} p99={np.percentile(ay_rel15,99):+.4f}"
    )

    # Print worst 12 semi-dark dips on rel5 (sharp 1-4px flecks) AND rel15 (medium blotches)
    def _fmt_keys(u4):
        ks = []
        for c in range(4):
            v = int(u4[c])
            if (v >> 31) != 0:
                ks.append(f"({v&1023},{(v>>10)&255},{(v>>18)&1023})")
        return "[" + ",".join(ks) + "]"

    # Also print a 5x5 grid around one mid-path fleck (pen==0) and one shadow-edge fleck (pen>0)
    for tag, arr_r in (("rel5 sharp flecks", rel5), ("rel15 blotches", rel15)):
        flat = arr_r.ravel()
        worst = np.argsort(flat)[:10]
        print(f"  Worst 10 {tag}:")
        for wi in worst:
            ry, rx = divmod(int(wi), x1 - x0)
            y, x = y0 + ry, x0 + rx
            hy, hx = min(y // 2, hh - 1), min(x // 2, hw - 1)
            u4 = arr3[1 - active_bank, hy, hx, :]
            n_s, m_b, a_y = _unpack_4slot_avg_y(u4)
            u4_nb = arr3[1 - active_bank, hy, min(hx + 2, hw - 1), :]
            _, m_nb, a_nb = _unpack_4slot_avg_y(u4_nb)
            print(
                f"    ({x:4d},{y:4d}) rel={arr_r[ry,rx]:+.3f} out={out_l[y,x]:.4f} hist={hist_l[y,x]:.4f} "
                f"b5={blur5[ry,rx]:.4f} z={g_z[y,x]:.3f} zn={g_z[y,min(x+4,w-1)]:.3f} "
                f"age={age[y,x]:4.1f} sig={sig_rel[y,x]:.3f} pen={pen[y,x]:.3f} sclr={int(sclr[y,x])} "
                f"di4=(n={int(n_s)} m={int(m_b)} ay={float(a_y):.3f} {_fmt_keys(u4)}) "
                f"nb+4=(m={int(m_nb)} ay={float(a_nb):.3f} {_fmt_keys(u4_nb)})"
            )
    # Dump a 5x5 pixel neighborhood of out_l and hist_l around worst rel5 pixel & an even/odd parity check!
    oe_00 = np.mean(roi_o[0::2, 0::2]); oe_01 = np.mean(roi_o[0::2, 1::2])
    oe_10 = np.mean(roi_o[1::2, 0::2]); oe_11 = np.mean(roi_o[1::2, 1::2])
    print(f"  2x2 parity means (y%2,x%2): (0,0)={oe_00:.4f} (0,1)={oe_01:.4f} (1,0)={oe_10:.4f} (1,1)={oe_11:.4f}")
    w0 = int(np.argmin(rel5))
    ry0, rx0 = divmod(w0, x1 - x0)
    cy, cx = y0 + ry0, x0 + rx0
    print(f"  5x5 out_l around worst rel5 ({cx},{cy}):")
    for dy in range(-2, 3):
        row = " ".join(f"{out_l[cy+dy, cx+dx]:.3f}" for dx in range(-2, 3))
        print(f"    y={cy+dy:4d}: {row}")
    # Also check a clean mid-path pixel (957, 201)
    for (px, py) in ((957, 201), (1081, 75), (1456, 251)):
        print(f"  5x5 out_l around ({px},{py}):")
        for dy in range(-2, 3):
            row = " ".join(f"{out_l[py+dy, px+dx]:.3f}" for dx in range(-2, 3))
            print(f"    y={py+dy:4d}: {row}")


def inspect_voxels(vf: Viewfinder) -> None:
    import numpy as np
    r1 = vf.tool("dump_texture", name="voxel_img", format="raw")
    r2 = vf.tool("dump_texture", name="voxel_shape_img", format="raw")
    p1 = r1.get("path") or r1.get("file") or r1.get("outputPath")
    p2 = r2.get("path") or r2.get("file") or r2.get("outputPath")
    v = np.frombuffer(Path(p1).read_bytes(), dtype=np.uint32).reshape(256, 128, 256)  # z, y, x
    s = np.frombuffer(Path(p2).read_bytes(), dtype=np.uint32).reshape(256, 128, 256)
    # Inspect ALL emitters across entire 256x128x256 volume
    em_mask = (v >> 31) != 0
    ez, ey, ex = np.where(em_mask)
    print(f"ALL emitters in 256x128x256: {len(ez)}")
    seen = {}
    for z, y, x in zip(ez, ey, ex):
        p = int(v[z, y, x])
        bid = (p >> 24) & 0x7F
        qlo = (p & 15, (p >> 4) & 15, (p >> 8) & 15)
        qhi = (((p >> 12) & 15) + 1, ((p >> 16) & 15) + 1, ((p >> 20) & 15) + 1)
        full = (qlo == (0, 0, 0) and qhi == (16, 16, 16))
        key = (bid, qlo, qhi, full)
        seen[key] = seen.get(key, 0) + 1
    for (bid, qlo, qhi, full), cnt in sorted(seen.items(), key=lambda kv: -kv[1])[:40]:
        print(f"  emitter id={bid:3d} cnt={cnt:4d} lo={qlo} hi={qhi} full={full}")
    # Also check ALL shape==7 (VOXEL_SHAPE_OTHER) and check any cells with shape==0 that have non-zero voxel_shape_img!
    non_em = (v != 0) & ((v >> 31) == 0)
    sh = (v >> 19) & 15
    bad_cube = non_em & (sh == 0) & ((s >> 30) == 3)  # shape==CUBE in voxel_img yet partial bit set in voxel_shape_img!
    print(f"Non-emitter shape==0 with partial voxel_shape_img: {int(np.sum(bad_cube))}")
    if np.any(bad_cube):
        bz, by, bx = np.where(bad_cube)
        bids, bcnts = np.unique((v[bz, by, bx] >> 24) & 0x7F, return_counts=True)
        print("  bad_cube block_ids:", list(zip(bids.tolist(), bcnts.tolist())))
    # Check ALL shape==7 cells by block_id
    sh7 = non_em & (sh == 7)
    s7z, s7y, s7x = np.where(sh7)
    print(f"ALL shape==7 (VOXEL_SHAPE_OTHER) cells: {len(s7z)}")
    s7_bids, s7_cnts = np.unique((v[s7z, s7y, s7x] >> 24) & 0x7F, return_counts=True)
    print("  shape==7 block_ids:", list(zip(s7_bids.tolist(), s7_cnts.tolist())))
    # Check shape==7 where voxel_shape_img has NO custom box (sw >> 30 != 3 -> treated as full cube!)
    sh7_nobox = sh7 & ((s >> 30) != 3)
    print(f"  shape==7 WITHOUT custom box (sw>>30 != 3): {int(np.sum(sh7_nobox))}")
    # Check shape==7 where custom box IS full cube (0,0,0)..(16,16,16)
    s_lo = (s & 15) | ((s >> 4) & 15) | ((s >> 8) & 15)
    s_hi = (((s >> 12) & 15) == 15) & (((s >> 16) & 15) == 15) & (((s >> 20) & 15) == 15)
    sh7_full = sh7 & ((s >> 30) == 3) & (s_lo == 0) & s_hi
    print(f"  shape==7 WITH full-cube AABB (0..16)^3: {int(np.sum(sh7_full))}")
    if np.any(sh7_full):
        fz, fy, fx = np.where(sh7_full)
        fb, fc = np.unique((v[fz, fy, fx] >> 24) & 0x7F, return_counts=True)
        print("    shape==7 full-cube block_ids:", list(zip(fb.tolist(), fc.tolist())))
    # Also check Channel 1 sun shadow & render settings
    rs = vf.tool("get_render_settings")
    print("render_settings:", {k: rs.get(k) for k in ("width", "height", "shadowDistance", "shadowResolution", "shaderPack") if k in rs})


def inspect_fireflies(vf: Viewfinder) -> None:
    import numpy as np
    from scipy.ndimage import uniform_filter

    res2 = vf.tool("dump_ssbo", index=2)
    path2 = res2.get("path") or res2.get("file") or res2.get("outputPath") or res2.get("binPath")
    arr2 = np.frombuffer(Path(path2).read_bytes(), dtype=np.uint32).reshape(-1, 2)
    n_px = arr2.shape[0] // 10
    w, h = 1920, n_px // 1920

    res3 = vf.tool("dump_ssbo", index=3)
    path3 = res3.get("path") or res3.get("file") or res3.get("outputPath") or res3.get("binPath")
    hw, hh = w // 2, h // 2
    arr3 = np.frombuffer(Path(path3).read_bytes(), dtype=np.uint32).reshape(2, hh, hw, 4)

    # Detect which bank in arr3 is 4-slot packed vs raw ReSTIR
    slot1_0 = float(np.mean((arr3[0, :, :, 1] >> 31) != 0))
    slot1_1 = float(np.mean((arr3[1, :, :, 1] >> 31) != 0))
    b4 = 0 if slot1_0 > slot1_1 else 1
    bc = 1 - b4

    active_bank = 0
    for b in (0, 1):
        base = (6 + b * 2) * n_px
        stats = arr2[base:base + 2 * n_px].reshape(n_px, 2, 2)[:, 1, 0]
        if int(np.sum(((stats >> 24) & 1) != 0)) > n_px // 2:
            active_bank = b
            break

    base = (6 + active_bank * 2) * n_px
    slots = arr2[base:base + 2 * n_px].reshape(h, w, 2, 2)
    f16 = slots[:, :, 0, :].view(np.float16).reshape(h, w, 4).astype(np.float32)
    hist_l = 0.2627 * f16[:, :, 0] + 0.6780 * f16[:, :, 1] + 0.0593 * f16[:, :, 2]
    stats = slots[:, :, 1, 0]
    valid = ((stats >> 24) & 1) != 0
    age = ((stats >> 8) & 255) * 0.1
    sig_rel = (stats & 255) * (2.0 / 255.0)
    pen = ((stats >> 16) & 255) * (2.5 / 255.0)

    opp_base = (6 + (1 - active_bank) * 2) * n_px
    opp_slots = arr2[opp_base:opp_base + 2 * n_px].reshape(h, w, 2, 2)
    out_f16 = opp_slots[:, :, 1, :].view(np.float16).reshape(h, w, 4).astype(np.float32)
    out_l = 0.2627 * out_f16[:, :, 0] + 0.6780 * out_f16[:, :, 1] + 0.0593 * out_f16[:, :, 2]

    g_base = active_bank * 2 * n_px
    g_slots = arr2[g_base:g_base + 2 * n_px].reshape(h, w, 2, 2)
    g_z = (g_slots[:, :, 1, 1] & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    g_nc = (g_slots[:, :, 1, 1] >> 16)

    # Coplanar mask: +/-2px neighbors have same depth (<4% z) and same quantized normal
    z_c = g_z[2:-2, 2:-2]
    z_tol = np.maximum(0.08, 0.04 * z_c)
    nc_c = g_nc[2:-2, 2:-2]
    cop = (
        valid[2:-2, 2:-2] & (z_c > 0.0)
        & (np.abs(g_z[:-4, 2:-2] - z_c) < z_tol) & (np.abs(g_z[4:, 2:-2] - z_c) < z_tol)
        & (np.abs(g_z[2:-2, :-4] - z_c) < z_tol) & (np.abs(g_z[2:-2, 4:] - z_c) < z_tol)
        & (g_nc[:-4, 2:-2] == nc_c) & (g_nc[4:, 2:-2] == nc_c)
        & (g_nc[2:-2, :-4] == nc_c) & (g_nc[2:-2, 4:] == nc_c)
    )
    nb_med = np.median(np.stack([
        out_l[:-4, 2:-2], out_l[4:, 2:-2], out_l[2:-2, :-4], out_l[2:-2, 4:]
    ], axis=0), axis=0)
    c_out = out_l[2:-2, 2:-2]
    c_hist = hist_l[2:-2, 2:-2]

    # Coplanar bright spikes ("starbursts"): center > 1.5x coplanar neighbor median
    bright_sp = cop & (c_out > 0.015) & (nb_med > 0.002) & (c_out > 1.5 * nb_med)
    # Coplanar dark spikes: center < 0.65x coplanar neighbor median
    dark_sp = cop & (nb_med > 0.008) & (c_out < 0.65 * nb_med)
    # Also check non-coplanar (foliage/grass/stairs) bright spikes where center > 2.5x local 5x5 median
    blur5 = uniform_filter(out_l, size=5)

    print(f"Active bank={active_bank}, arr3 4slot_bank={b4} (s1_0={slot1_0:.2f}, s1_1={slot1_1:.2f})")
    print(f"  Coplanar bright spikes (>1.5x nb_med): {int(np.sum(bright_sp))}")
    print(f"  Coplanar dark spikes   (<0.65x nb_med): {int(np.sum(dark_sp))}")

    def _fmt_keys(u4):
        ks = []
        for c in range(4):
            v = int(u4[c])
            if (v >> 31) != 0:
                ks.append(f"({v&1023},{(v>>10)&255},{(v>>18)&1023})")
        return "[" + ",".join(ks) + "]"

    for label, mask, sort_hi in (
        ("Top 12 COPLANAR bright spikes (>1.5x nb_med)", bright_sp, True),
        ("Top 12 COPLANAR dark spikes (<0.65x nb_med)", dark_sp, False),
    ):
        ys, xs = np.where(mask)
        if len(ys) == 0:
            continue
        ratios = c_out[ys, xs] / np.maximum(nb_med[ys, xs], 1e-4)
        order = np.argsort(-ratios if sort_hi else ratios)[:12]
        print(f"  {label}:")
        for i in order:
            ry, rx = int(ys[i]), int(xs[i])
            y, x = ry + 2, rx + 2
            hy, hx = min(y // 2, hh - 1), min(x // 2, hw - 1)
            u4 = arr3[b4, hy, hx, :]
            ns, mb, ay = _unpack_4slot_avg_y(u4)
            uc = arr3[bc, hy, hx, :]
            cw = float(uc[2:3].view(np.float32)[0]) * float(uc[3:4].view(np.float32)[0]) if (uc[0] >> 31) else 0.0
            cm = int((uc[1] >> 20) & 2047)
            print(
                f"    ({x:4d},{y:4d}) z={g_z[y,x]:5.1f} r={ratios[i]:5.2f}x out={out_l[y,x]:.4f} hist={hist_l[y,x]:.4f} nb={nb_med[ry,rx]:.4f} "
                f"age={age[y,x]:4.1f} sig={sig_rel[y,x]:.2f} pen={pen[y,x]:.2f} "
                f"di4=(n={int(ns)} m={int(mb)} ay={float(ay):.3f} {_fmt_keys(u4)}) di_c=(M={cm} Wp={cw:.3f})"
            )

    # Distant coplanar surface noise check (z in [12..45m], lit)
    dist_m = cop & (z_c >= 12.0) & (z_c <= 45.0) & (nb_med > 0.004)
    if np.any(dist_m):
        rel_d = (c_out[dist_m] - nb_med[dist_m]) / nb_med[dist_m]
        print(
            f"  Distant COPLANAR z=[12..45m] lit={int(np.sum(dist_m))}: rel std={np.std(rel_d):.4f} "
            f"p01={np.percentile(rel_d,1):+.3f} p05={np.percentile(rel_d,5):+.3f} "
            f"p95={np.percentile(rel_d,95):+.3f} p99={np.percentile(rel_d,99):+.3f} "
            f"<-20%:{int(np.sum(rel_d<-0.20))} >+20%:{int(np.sum(rel_d>0.20))}"
        )


def inspect_grass(vf: Viewfinder) -> None:
    import numpy as np
    from scipy.ndimage import uniform_filter

    # Dump colortex1 (material mask in gbuffer0.y high byte), bufferObject.2 (Ch3 DI), rtgi_accum_img (Ch2 GI)
    r_g1 = vf.tool("dump_texture", name="colortex1", format="raw")
    r_gi = vf.tool("dump_texture", name="rtgi_accum_img", format="raw")
    r_b2 = vf.tool("dump_ssbo", index=2)
    p_g1 = r_g1.get("path") or r_g1.get("file") or r_g1.get("outputPath")
    p_gi = r_gi.get("path") or r_gi.get("file") or r_gi.get("outputPath")
    p_b2 = r_b2.get("path") or r_b2.get("file") or r_b2.get("outputPath")

    arr2 = np.frombuffer(Path(p_b2).read_bytes(), dtype=np.uint32).reshape(-1, 2)
    n_px = arr2.shape[0] // 10
    w, h = 1920, n_px // 1920

    # Inspect colortex1 format size
    raw_g1 = Path(p_g1).read_bytes()
    bpg = len(raw_g1) // (w * h)
    print(f"colortex1: {len(raw_g1)} B ({bpg} B/px)")
    if bpg == 16:
        g1 = np.frombuffer(raw_g1, dtype=np.float32).reshape(h, w, 4)
        u16_y = np.round(np.clip(g1[:, :, 1], 0.0, 1.0) * 65535.0).astype(np.uint32)
    elif bpg == 8:
        g1 = np.frombuffer(raw_g1, dtype=np.uint16).reshape(h, w, 4)
        u16_y = g1[:, :, 1].astype(np.uint32)
    else:
        g1 = np.frombuffer(raw_g1, dtype=np.uint8).reshape(h, w, bpg)
        u16_y = g1[:, :, 1].astype(np.uint32) * 257
    mat = (u16_y >> 8) & 0xFF
    is_fol = ((mat >= 2) & (mat <= 5)) | (mat == 14) | (mat == 15)
    print(f"Foliage pixels: {int(np.sum(is_fol))} (grass/plants 2-4,14-15: {int(np.sum(is_fol & (mat != 5)))}, leaves 5: {int(np.sum(mat == 5))})")

    active_bank = 0
    for b in (0, 1):
        base = (6 + b * 2) * n_px
        stats = arr2[base:base + 2 * n_px].reshape(n_px, 2, 2)[:, 1, 0]
        if int(np.sum(((stats >> 24) & 1) != 0)) > n_px // 2:
            active_bank = b
            break
    base = (6 + active_bank * 2) * n_px
    slots = arr2[base:base + 2 * n_px].reshape(h, w, 2, 2)
    stats = slots[:, :, 1, 0]
    age = ((stats >> 8) & 255) * 0.1
    sig_rel = (stats & 255) * (2.0 / 255.0)
    pen = ((stats >> 16) & 255) * (2.5 / 255.0)
    opp_base = (6 + (1 - active_bank) * 2) * n_px
    opp_slots = arr2[opp_base:opp_base + 2 * n_px].reshape(h, w, 2, 2)
    out_f16 = opp_slots[:, :, 1, :].view(np.float16).reshape(h, w, 4).astype(np.float32)
    di_l = 0.2627 * out_f16[:, :, 0] + 0.6780 * out_f16[:, :, 1] + 0.0593 * out_f16[:, :, 2]

    b5_di = uniform_filter(di_l, size=5)
    fol_lit = is_fol & (di_l > 0.005)
    if np.any(fol_lit):
        r_fol = di_l[fol_lit] / np.maximum(b5_di[fol_lit], 0.003)
        print(
            f"Ch3 DI on foliage (n={int(np.sum(fol_lit))}): p50={np.percentile(di_l[fol_lit],50):.4f} "
            f"p99={np.percentile(di_l[fol_lit],99):.4f} max={np.max(di_l[fol_lit]):.4f} "
            f"ratio>2x:{int(np.sum(r_fol>2.0))} ratio>3x:{int(np.sum(r_fol>3.0))} age<5:{100*np.mean(age[fol_lit]<5.0):.1f}%"
        )

    # Check Ch2 Indirect GI (rtgi_accum_img, rgba32f half-res)
    raw_gi = Path(p_gi).read_bytes()
    gi = np.frombuffer(raw_gi, dtype=np.float32).reshape(h // 2, w // 2, 4)
    gi_l = 0.2627 * gi[:, :, 0] + 0.6780 * gi[:, :, 1] + 0.0593 * gi[:, :, 2]
    b5_gi = uniform_filter(gi_l, size=5)
    gi_lit = gi_l > 0.005
    if np.any(gi_lit):
        r_gi_arr = gi_l[gi_lit] / np.maximum(b5_gi[gi_lit], 0.003)
        print(
            f"Ch2 RTGI accum (n={int(np.sum(gi_lit))}): p50={np.percentile(gi_l[gi_lit],50):.4f} "
            f"p99={np.percentile(gi_l[gi_lit],99):.4f} max={np.max(gi_l[gi_lit]):.4f} "
            f"ratio>2x:{int(np.sum(r_gi_arr>2.0))} ratio>3x:{int(np.sum(r_gi_arr>3.0))}"
        )


def main() -> int:
    vf = Viewfinder()
    if "--voxels" in sys.argv:
        inspect_voxels(vf)
        return 0
    if "--fireflies" in sys.argv:
        inspect_fireflies(vf)
        return 0
    if "--grass" in sys.argv:
        inspect_grass(vf)
        return 0
    if "--sigma" in sys.argv:
        inspect_sigma(vf)
        return 0
    if "--di" in sys.argv:
        inspect_di(vf)
        return 0
    if "--grid" in sys.argv:
        inspect_grid(vf)
        return 0
    if "--holes" in sys.argv:
        inspect_holes(vf)
        return 0
    if "--mottle" in sys.argv:
        inspect_mottle(vf)
        return 0
    hdr_res = vf.tool("inspect_ssbo", index=9, offset=2048, bytes=64)
    words = unpack_uints(hdr_res)
    if len(words) < 16:
        print("Raw response:", hdr_res)
        return 1

    print("=== Entity Grid Header (bufferObject.9 @ +2048 B) ===")
    print(f"capture_even={words[0]}  capture_odd={words[1]}  active_tri_count={words[2]}  ref_cursor={words[3]}")
    for label, base in (("even", 4), ("odd", 10)):
        min_inv = words[base:base + 3]
        max_q = words[base + 3:base + 6]
        if min_inv[0] > 0 and max_q[0] > 0:
            bmin = [(0xFFFF - v) / 256.0 for v in min_inv]
            bmax = [v / 256.0 for v in max_q]
            print(f"  AABB[{label}]: min=({bmin[0]:.2f}, {bmin[1]:.2f}, {bmin[2]:.2f})  max=({bmax[0]:.2f}, {bmax[1]:.2f}, {bmax[2]:.2f})")
        else:
            print(f"  AABB[{label}]: empty ({min_inv}, {max_q})")

    n_tri = min(words[2], 2)
    if n_tri > 0:
        tri_off = 2048 + (16 + 28 + 24 + 1728 + 4 * 55296 + 65536) * 4
        tri_res = vf.tool("inspect_ssbo", index=9, offset=tri_off, bytes=n_tri * 48)
        twords = unpack_uints(tri_res)
        print(f"=== First {n_tri} captured triangles ===")
        for i in range(n_tri):
            w = twords[i * 12:(i + 1) * 12]
            v0 = [struct.unpack("<f", struct.pack("<I", x))[0] for x in w[0:3]]
            e1 = [struct.unpack("<f", struct.pack("<I", x))[0] for x in w[4:7]]
            e2 = [struct.unpack("<f", struct.pack("<I", x))[0] for x in w[8:11]]
            meta0 = w[3]
            mask16 = meta0 & 0xFFFF
            alpha = (meta0 >> 16) & 0xFF
            flags = meta0 >> 24
            alb = [((w[7] >> (8 * c)) & 0xFF) / 255.0 for c in range(3)]
            print(
                f"  tri[{i}]: v0=({v0[0]:.2f},{v0[1]:.2f},{v0[2]:.2f}) "
                f"e1=({e1[0]:.2f},{e1[1]:.2f},{e1[2]:.2f}) "
                f"e2=({e2[0]:.2f},{e2[1]:.2f},{e2[2]:.2f}) "
                f"mask16=0x{mask16:04x} alpha={alpha} flags={flags} "
                f"alb=({alb[0]:.2f},{alb[1]:.2f},{alb[2]:.2f}) id={w[11]}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
