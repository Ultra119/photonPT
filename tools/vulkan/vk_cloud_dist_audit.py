#!/usr/bin/env python3
"""Audit live cloud distribution from SSBO5 (clouds_params) and colortex8 (4-level coverage clipmap)."""

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from viewfinder_benchmark import Viewfinder  # noqa: E402


def lowbias32(x: int) -> int:
    x &= 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def clouds_day_hash(idx: int, salt: int) -> float:
    h = lowbias32(((idx & 0xFFFFFFFF) * 747796405) ^ salt)
    return float(h & 0x00FFFFFF) / 16777216.0


def cf_hash_u(px: int, py: int, salt: int) -> int:
    h = ((px & 0xFFFFFFFF) * 374761393 + (py & 0xFFFFFFFF) * 668265263 + (salt & 0xFFFFFFFF) * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & 0xFFFFFFFF


def cloud_zone_corner_id(cx: int, cy: int) -> int:
    r = float(cf_hash_u(cx, cy, 1543)) / 4294967295.0
    if r < 0.22:
        return 0
    if r < 0.64:
        return 1
    if r < 0.82:
        return 2
    return 3


def dry_day_name(day_idx: int) -> tuple[float, str, float]:
    pick = clouds_day_hash(day_idx, 0x2A6D365B)
    if pick < 0.040:
        return pick, "clear", 0.0
    if pick < 0.060:
        return pick, "cirrostratus", 0.0
    if pick < 0.075:
        return pick, "altostratus", 0.0
    if pick < 0.090:
        return pick, "altocumulus", 0.0
    if pick < 0.380:
        return pick, "cumulus(85%+base)", 1.0
    if pick < 0.470:
        return pick, "scattered", 0.0
    if pick < 0.610:
        return pick, "stratocumulus", 0.0
    if pick < 0.800:
        return pick, "undulatus", 1.0
    if pick < 0.840:
        return pick, "broken_overcast", 0.45
    if pick < 0.870:
        return pick, "scattered(2)", 0.0
    if pick < 0.905:
        return pick, "isolated_cb", 0.85
    if pick < 0.940:
        return pick, "cumulonimbus", 0.85
    if pick < 0.970:
        return pick, "stratus", 0.0
    return pick, "asperitas", 0.0


def unpack_cloud_morph(val: float) -> tuple[float, float, float, float]:
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    u0 = (bits & 0xFF) / 255.0
    u1 = ((bits >> 8) & 0xFF) / 255.0
    u2 = ((bits >> 16) & 0xFF) / 255.0
    u3 = ((bits >> 24) & 0xFF) / 255.0
    w = max(0.0, min(1.0, (u3 - 2.0 / 255.0) * (255.0 / 122.0)))
    return (u0, u1, u2, w)


def read_ssbo5_state(vf: Viewfinder) -> dict:
    hdr = vf.tool("inspect_ssbo", index=5, offsetBytes=0, lengthBytes=64)
    h_u32 = [int(x) for x in hdr.get("preview", {}).get("uint32", [])]
    h_f = struct.unpack("<16f", struct.pack("<16I", *h_u32))

    # cloud_d1_geom..cloud_d1_high start at 1310784 + 8*16 = 1310912 (6 vec4 = 96 bytes = 24 uint32)
    tail = vf.tool("inspect_ssbo", index=5, offsetBytes=1310912, lengthBytes=96)
    t_u32 = [int(x) for x in tail.get("preview", {}).get("uint32", [])]
    t_f = struct.unpack("<24f", struct.pack("<24I", *t_u32))

    return {
        "light": h_f[0:4],
        "origin": h_f[4:8],
        "fine": h_f[8:12],
        "meta": h_f[12:16],
        "geom": t_f[0:4],
        "low": t_f[4:8],
        "conv": t_f[8:12],
        "org": t_f[12:16],
        "opt": t_f[16:20],
        "high": t_f[20:24],
    }


def load_colortex8(vf: Viewfinder) -> np.ndarray:
    res = vf.tool("dump_texture", name="colortex8", format="raw")
    p = Path(res["path"])
    raw = p.read_bytes()
    # RGBA16 UNORM: 512x512x4 uint16 = 2,097,152 bytes; RGBA16F same size (check dtype)
    fmt = str(res.get("format", "")).lower()
    if len(raw) == 512 * 512 * 8:
        if "sfloat" in fmt or "16f" in fmt:
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(512, 512, 4)
        else:
            arr = np.frombuffer(raw, dtype=np.uint16).astype(np.float32).reshape(512, 512, 4) / 65535.0
    elif len(raw) == 512 * 512 * 16:
        arr = np.frombuffer(raw, dtype=np.float32).reshape(512, 512, 4)
    else:
        raise RuntimeError(f"Unexpected colortex8 raw size {len(raw)} ({res})")
    return arr, res


def analyze_colortex8(arr: np.ndarray, show_ascii: bool = True) -> None:
    pitches = [64.0, 160.0, 400.0, 1024.0]
    tiles = [(0, 0), (1, 0), (0, 1), (1, 1)]
    print("\n=== colortex8.z (coverage) & .w (topType) per clipmap tile ===")
    for lvl, ((tx, ty), pitch) in enumerate(zip(tiles, pitches)):
        sub = arr[ty * 256 : (ty + 1) * 256, tx * 256 : (tx + 1) * 256]
        cov = sub[:, :, 2]
        top = sub[:, :, 3]
        half_km = 128.0 * pitch / 1000.0
        nz = (cov > 0.085).mean() * 100.0
        print(
            f"  L{lvl} (pitch={pitch:4.0f}m, ±{half_km:5.1f}km): "
            f"cov mean={cov.mean():.3f} max={cov.max():.3f} >0.085={nz:5.1f}% | "
            f"top mean={top.mean():.3f}"
        )

    # Radial breakdown on L3 (1024m pitch, ±131 km) & L2 (400m pitch, ±51.2 km)
    print("\n=== Radial coverage profile from camera (colortex8.z) ===")
    bins = [(0, 5), (5, 10), (10, 20), (20, 35), (35, 50), (50, 75), (75, 100), (100, 125)]
    for r0, r1 in bins:
        # Pick finest tile that fully covers r1
        if r1 <= 8:
            lvl = 0
        elif r1 <= 20:
            lvl = 1
        elif r1 <= 50:
            lvl = 2
        else:
            lvl = 3
        tx, ty = tiles[lvl]
        pitch = pitches[lvl]
        cov = arr[ty * 256 : (ty + 1) * 256, tx * 256 : (tx + 1) * 256, 2]
        ys, xs = np.mgrid[0:256, 0:256]
        dx = (xs + 0.5 - 128.0) * pitch / 1000.0
        dz = (ys + 0.5 - 128.0) * pitch / 1000.0
        r = np.hypot(dx, dz)
        m = (r >= r0) & (r < r1)
        vals = cov[m]
        pct = (vals > 0.085).mean() * 100.0
        # Check azimuthal uniformity across 8 octants
        ang = (np.degrees(np.arctan2(dz[m], dx[m])) + 360.0) % 360.0
        oct_pcts = []
        for k in range(8):
            om = (ang >= k * 45) & (ang < (k + 1) * 45)
            oct_pcts.append(f"{(vals[om] > 0.085).mean() * 100:3.0f}%")
        print(
            f"  r={r0:3d}..{r1:3d} km (L{lvl}): mean={vals.mean():.3f} >0.085={pct:5.1f}% | "
            f"8 octants: {' '.join(oct_pcts)}"
        )

    if show_ascii:
        # 32x32 ASCII map of L3 (±131 km, each char ~8.2 km)
        cov3 = arr[256:512, 256:512, 2]
        # Scan interior 160x160 km region of GPU L3 map for 360-deg horizon-ring traps:
        # bald inside r <= 14 km (<5% cloudy) while >=6/8 octants at r=28..42 km are >60% cloudy.
        ys3, xs3 = np.mgrid[0:256, 0:256]
        ring_traps = 0
        bald_14 = 0
        clear_pts = 0
        total_pts = 0
        for cy in range(44, 212, 4):
            for cx in range(44, 212, 4):
                total_pts += 1
                if cov3[cy, cx] <= 0.085:
                    clear_pts += 1
                dx = xs3 - cx
                dy = ys3 - cy
                r2 = dx * dx + dy * dy
                inner = cov3[r2 <= 14 * 14]
                if (inner > 0.085).mean() < 0.05:
                    bald_14 += 1
                    rm = (r2 >= 26 * 26) & (r2 <= 42 * 42)
                    ang = (np.degrees(np.arctan2(dy[rm], dx[rm])) + 360.0) % 360.0
                    rv = cov3[rm]
                    cloudy_oct = sum(1 for k in range(8) if (rv[(ang >= k * 45) & (ang < (k + 1) * 45)] > 0.085).mean() > 0.60)
                    if cloudy_oct >= 6:
                        ring_traps += 1
        print(
            f"\n=== GPU L3 172x172 km uniformity check ({total_pts} sample origins) ===\n"
            f"  Clear overhead (cov<=0.085):       {clear_pts/total_pts*100:5.1f}%\n"
            f"  Bald r<=14km (<5% cloud):          {bald_14/total_pts*100:5.1f}%\n"
            f"  360-deg horizon-ring traps:        {ring_traps/total_pts*100:5.1f}% ({ring_traps}/{total_pts})"
        )
        ds = cov3.reshape(32, 8, 32, 8).mean(axis=(1, 3))
        chars = " .:-=+*#%@"
        print("\n=== Top-down ASCII map of L3 coverage (±131 km, '+' = camera center) ===")
        for j in range(32):
            row = []
            for i in range(32):
                if (i in (15, 16)) and (j in (15, 16)):
                    row.append("+")
                else:
                    idx = min(len(chars) - 1, int(ds[j, i] * len(chars)))
                    row.append(chars[idx])
            print("  " + "".join(row))


def zone_w_clear_no_warp(wx: float, wz: float, smix: float) -> tuple[float, float, list[int]]:
    # Matches cloud_zone_cell_weights without noisetex warp (gives exact lattice cell & corner IDs)
    zpx = (0.84 * wx + 0.54 * wz) / 52000.0
    zpy = (-0.54 * wx + 0.84 * wz) / 52000.0
    cx = math.floor(zpx)
    cy = math.floor(zpy)
    fx = zpx - cx
    fy = zpy - cy
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    cw = [(1.0 - ux) * (1.0 - uy), ux * (1.0 - uy), (1.0 - ux) * uy, ux * uy]
    ids = [cloud_zone_corner_id(cx + (i & 1), cy + (i >> 1)) for i in range(4)]
    w_clear = sum(cw[i] * smix for i in range(4) if ids[i] == 0)
    t = max(0.0, min(1.0, (w_clear - 0.28) / (0.68 - 0.28)))
    clear_cut = 1.0 - (t * t * (3.0 - 2.0 * t))
    return w_clear, clear_cut, ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", action="store_true", help="Print dry_day_profile + clear-hole audit for days 0..30")
    ap.add_argument("--no-live", action="store_true", help="Skip Viewfinder live inspection")
    ap.add_argument("--sweep-days", default="", help="Sweep live Minecraft days e.g. 0..15 (reads colortex8 radial stats)")
    ap.add_argument("--tick", type=int, default=2000, help="Time of day tick for --sweep-days")
    args = ap.parse_args()

    if args.days:
        wind_x = 25.0 * math.cos(math.radians(30.0))
        wind_z = 25.0 * math.sin(math.radians(30.0))
        print("=== dry_day_profile + 52 km zone clear-hole check at cam=(-547,-625), tick=2000 ===")
        print("  Day | Profile              | smix | w_clear(0) | clear_cut(0) | r_bald_km | corners")
        for d in range(31):
            pick, name, smix = dry_day_name(d)
            world_age = ((d % 128) * 24000.0 + args.tick) / 20.0
            adv_x = -547.0 - 0.5 * wind_x * world_age
            adv_z = -625.0 - 0.5 * wind_z * world_age
            wc, cc, ids = zone_w_clear_no_warp(adv_x, adv_z, smix)
            # Estimate bald hole radius around camera (max r where clear_cut < 0.05 in all 8 dirs)
            r_bald = 0
            if cc < 0.05:
                for r_km in range(2, 60, 2):
                    all_bald = True
                    for k in range(8):
                        ang = k * math.pi / 4.0
                        _, cc2, _ = zone_w_clear_no_warp(adv_x + r_km * 1000.0 * math.cos(ang), adv_z + r_km * 1000.0 * math.sin(ang), smix)
                        if cc2 >= 0.05:
                            all_bald = False
                            break
                    if all_bald:
                        r_bald = r_km
                    else:
                        break
            flag = " <-- BALD HOLE!" if cc < 0.15 and smix > 0.01 else (" <-- SUPPRESSED" if cc < 0.65 and smix > 0.01 else "")
            print(f"  {d:3d} | {name:20s} | {smix:4.2f} | {wc:10.3f} | {cc:12.3f} | {r_bald:7d}km | {ids}{flag}")

        # Monte Carlo over 20,000 random points for smix=1.0
        rng = np.random.default_rng(42)
        pts = rng.uniform(-500000.0, 500000.0, size=(20000, 2))
        n_bald = 0
        n_ring = 0
        n_sup = 0
        for wx, wz in pts:
            wc, cc, _ = zone_w_clear_no_warp(float(wx), float(wz), 1.0)
            if cc < 0.01:
                n_bald += 1
                # Check if clouds surround at 35 km in >= 6 of 8 directions
                surr = 0
                for k in range(8):
                    ang = k * math.pi / 4.0
                    _, cc2, _ = zone_w_clear_no_warp(float(wx) + 35000.0 * math.cos(ang), float(wz) + 35000.0 * math.sin(ang), 1.0)
                    if cc2 > 0.5:
                        surr += 1
                if surr >= 6:
                    n_ring += 1
            if cc < 0.5:
                n_sup += 1
        print(f"\n=== Area statistics for spatial_mix=1.0 (20k random world positions) ===")
        print(f"  Strictly 0% overhead (clear_cut < 0.01): {n_bald/200.0:.1f}% of world area")
        print(f"  Overhead bald + >=6/8 octants cloudy at 35km (360° horizon ring): {n_ring/200.0:.1f}% of world area")
        print(f"  Heavily suppressed overhead (clear_cut < 0.50): {n_sup/200.0:.1f}% of world area")

    if args.no_live:
        return 0

    vf = Viewfinder()
    if args.sweep_days:
        a, b = [int(x) for x in args.sweep_days.split("..")]
        vf.tool("control_ticks", action="freeze")
        print(f"\n=== Live radial sweep Days {a}..{b} @ tick {args.tick} ===")
        print("  Day | Profile              | smix | r0-10km | r10-20k | r20-35k | r35-50k | r50-80k | r80-120k")
        for d in range(a, b + 1):
            pick, name, _ = dry_day_name(d)
            vf.tool("set_scene", time=d * 24000 + args.tick, weather="clear")
            vf.tool("profile_frames", frames=3, maxSeconds=10, includeSamples=False)
            st = read_ssbo5_state(vf)
            arr, _ = load_colortex8(vf)
            smix = st["conv"][2]
            # Radial >0.085 %
            pitches = [64.0, 160.0, 400.0, 1024.0]
            tiles = [(0, 0), (1, 0), (0, 1), (1, 1)]
            vals_str = []
            for r0, r1 in [(0, 10), (10, 20), (20, 35), (35, 50), (50, 80), (80, 120)]:
                lvl = 1 if r1 <= 20 else (2 if r1 <= 50 else 3)
                tx, ty = tiles[lvl]
                pitch = pitches[lvl]
                cov = arr[ty * 256 : (ty + 1) * 256, tx * 256 : (tx + 1) * 256, 2]
                ys, xs = np.mgrid[0:256, 0:256]
                r = np.hypot((xs + 0.5 - 128.0) * pitch / 1000.0, (ys + 0.5 - 128.0) * pitch / 1000.0)
                pct = (cov[(r >= r0) & (r < r1)] > 0.085).mean() * 100.0
                vals_str.append(f"{pct:6.1f}%")
            print(f"  {d:3d} | {name:20s} | {smix:4.2f} | " + " | ".join(vals_str))
        return 0

    st = read_ssbo5_state(vf)
    print("=== Live SSBO5 Cloud State ===")
    print(f"  light_dir   = {st['light'][:3]}, rainStrength = {st['light'][3]:.3f}")
    print(f"  coarse_orig = ({st['origin'][0]:.1f}, {st['origin'][1]:.1f}), max_depth={st['origin'][2]:.1f}")
    print(f"  fine_orig   = ({st['fine'][0]:.1f}, {st['fine'][1]:.1f}), z_pow={st['fine'][2]:.2f}")
    print(f"  geometry    = base_r={st['geom'][0]:.1f}, base_depth={st['geom'][1]:.1f}, tower_h={st['geom'][2]:.1f}, max_depth={st['geom'][3]:.1f}")
    print(f"  low_shape   = cov=({st['low'][0]:.3f}, {st['low'][1]:.3f}), stratus={st['low'][2]:.3f}, dev={st['low'][3]:.3f}")
    print(f"  convection  = tower={st['conv'][0]:.3f}, anvil={st['conv'][1]:.3f}, spatial_mix={st['conv'][2]:.3f}, shear={st['conv'][3]:.3f}")
    ndf = unpack_cloud_morph(st["org"][0])
    shp = unpack_cloud_morph(st["org"][1])
    ice = unpack_cloud_morph(st["org"][2])
    mid = unpack_cloud_morph(st["org"][3])
    od = unpack_cloud_morph(st["opt"][1])
    m3 = unpack_cloud_morph(st["opt"][2])
    print(f"  hzd_ndf     = foot={ndf[0]:.3f}, cov_bias={(ndf[1]-0.5)*1.2:+.3f}, type_bias={(ndf[2]-0.5)*2.0:+.3f}, scat={ndf[3]:.3f}")
    print(f"  hzd_shape   = max_h={shp[0]:.3f}, h_var={shp[1]*0.4:.3f}, h_from_cov={shp[2]:.3f}, table_cu={shp[3]:.3f}")
    print(f"  org_ice     = elong={ice[0]:.3f}, bank_sc={1.0+1.2*ice[1]:.2f}, uncinus={ice[2]:.3f}, veil={ice[3]:.3f}")
    print(f"  mid_wave    = altocu={mid[0]:.3f}, altost={mid[1]:.3f}, streets={mid[2]:.3f}, undul={mid[3]:.3f}")
    print(f"  optics      = ext={st['opt'][0]:.4f}, detail_type={od[0]:.3f}, rain_open={od[3]:.3f}, asperitas={m3[0]:.3f}, cb_mass={m3[1]:.3f}, frac={m3[3]:.3f}")
    print(f"  high_rays   = cirrus={st['high'][0]:.3f}, cc={st['high'][1]:.3f}, nlc={st['high'][2]:.3f}, rays={st['high'][3]:.3f}")

    arr, meta = load_colortex8(vf)
    print(f"\n  colortex8 dump meta: format={meta.get('format')}, width={meta.get('width')}, height={meta.get('height')}")
    analyze_colortex8(arr, show_ascii=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
