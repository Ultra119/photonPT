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
            # Spatial patch analysis in shadow interior (bottom-center & center)
            if int(np.sum(valid)) > n_px // 2:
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
        if len(lum) > 0:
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


def main() -> int:
    vf = Viewfinder()
    if "--sigma" in sys.argv:
        inspect_sigma(vf)
        return 0
    if "--di" in sys.argv:
        inspect_di(vf)
        return 0
    if "--grid" in sys.argv:
        inspect_grid(vf)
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
        tri_off = 2048 + (16 + 28 + 1728 + 4 * 55296 + 65536) * 4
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
