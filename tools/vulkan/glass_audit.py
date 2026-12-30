#!/usr/bin/env python3
"""Audit multi-layer stained glass color transmission (live Viewfinder + offline math)."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from viewfinder_benchmark import Viewfinder

# Exact Rec.709 -> Rec.2020 (row-major, matches shaders/include/utility/color.glsl)
REC709_TO_2020 = (
    (0.6274039, 0.3292830, 0.0433131),
    (0.0690973, 0.9195404, 0.0113623),
    (0.0163914, 0.0880133, 0.8955953),
)

REC2020_TO_709 = (
    (1.6604910, -0.5876411, -0.0728499),
    (-0.1245505, 1.1328999, -0.0083494),
    (-0.0181508, -0.1005789, 1.1187297),
)

GLASS_NAMES = [
    "red", "orange", "yellow", "brown",
    "green", "lime", "blue", "light_blue",
    "cyan", "purple", "magenta", "pink",
    "black", "white", "gray", "light_gray",
]


def mat3_mul(m, v):
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def voxel_tint_color(idx: int):
    pair = idx >> 1
    if pair < 2:
        w = 0x015A011A if pair == 0 else 0x013601AA
    elif pair < 4:
        w = 0x01A501A1 if pair == 2 else 0x0A730A21
    elif pair < 6:
        w = 0x0A170AA1 if pair == 4 else 0x074A0A1A
    else:
        w = 0x09990111 if pair == 6 else 0x07770333
    p = w >> ((idx & 1) * 16)
    return (
        float(p & 15) * 0.1,
        float((p >> 4) & 15) * 0.1,
        float((p >> 8) & 15) * 0.1,
    )


def clamp01(v):
    return tuple(max(0.0, min(1.0, x)) for x in v)


def vec_mul(a, b):
    return (a[0] * b[0], a[1] * b[1], a[2] * b[2])


def offline_stack_audit():
    print("=== OFFLINE MULTI-LAYER STAINED GLASS STACKING AUDIT ===")
    print("Comparing CURRENT (multiply in Rec.2020) vs EXACT Rec.709 Beer-Lambert (multiply in Rec.709 -> Rec.2020)\n")
    combos = [
        ("red", "red"),
        ("red", "red", "red"),
        ("green", "green"),
        ("blue", "blue"),
        ("red", "yellow"),
        ("red", "green"),
        ("red", "blue"),
        ("yellow", "blue"),
        ("yellow", "light_blue"),
        ("yellow", "cyan"),
        ("cyan", "magenta"),
        ("magenta", "yellow"),
        ("orange", "blue"),
        ("red", "cyan"),
        ("white", "red"),
        ("black", "red"),
        ("red", "yellow", "blue"),
    ]
    name_to_idx = {n: i for i, n in enumerate(GLASS_NAMES)}
    hdr = f"{'Stack':<26} | {'Curr (2020->709)':<22} | {'Exact 709':<22} | {'MaxErr':>6} | {'Note'}"
    print(hdr)
    print("-" * len(hdr))
    for combo in combos:
        tr_2020 = (1.0, 1.0, 1.0)
        tr_709 = (1.0, 1.0, 1.0)
        for name in combo:
            c709 = voxel_tint_color(name_to_idx[name])
            c2020 = clamp01(mat3_mul(REC709_TO_2020, c709))
            tr_2020 = vec_mul(tr_2020, c2020)
            tr_709 = vec_mul(tr_709, c709)
        curr_as_709 = mat3_mul(REC2020_TO_709, tr_2020)
        max_err = max(abs(curr_as_709[i] - tr_709[i]) for i in range(3))
        neg_flag = "OUT-OF-GAMUT(-)" if min(curr_as_709) < -0.005 else ""
        ratio_flag = ""
        if sum(tr_709) > 1e-4:
            r = sum(curr_as_709) / sum(tr_709)
            if r > 1.35:
                ratio_flag = f"TOO BRIGHT ({r:.2f}x)"
            elif r < 0.78:
                ratio_flag = f"TOO DARK ({r:.2f}x)"
        note = " ".join(x for x in (neg_flag, ratio_flag) if x)
        label = " + ".join(combo)
        print(
            f"{label:<26} | ({curr_as_709[0]:+.3f},{curr_as_709[1]:+.3f},{curr_as_709[2]:+.3f}) | "
            f"({tr_709[0]:+.3f},{tr_709[1]:+.3f},{tr_709[2]:+.3f}) | {max_err:6.3f} | {note}"
        )


def live_scene_audit(row_y=None):
    print("\n=== LIVE SCENE AUDIT (Viewfinder) ===")
    vf = Viewfinder()
    c0 = vf.tool("inspect_texture", name="colortex0", samples=1, x=0, y=0)
    w = int(c0.get("width", 1920))
    h = int(c0.get("height", 1006))
    print(f"Framebuffer: {w}x{h}")

    if row_y is not None:
        print(f"\n--- Horizontal strip at y = {row_y} (from x=0.45w to 0.95w) ---")
        print(f"{'x/w':>5} {'x_px':>5} | {'colortex0 (709)':<24} | {'colortex2 (filter)':<24} | {'colortex13 (transl)':<26} | {'c7.z,w (refl)':<14} | {'d0 / d1'}")
        for frac in [0.45, 0.50, 0.52, 0.55, 0.58, 0.60, 0.63, 0.66, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
            x = int(w * frac)
            y = row_y
            p0 = vf.tool("inspect_texture", name="colortex0", x=x, y=y, samples=1)
            p2 = vf.tool("inspect_texture", name="colortex2", x=x, y=y, samples=1)
            p13 = vf.tool("inspect_texture", name="colortex13", x=x, y=y, samples=1)
            p7 = vf.tool("inspect_texture", name="colortex7", x=x, y=y, samples=1)
            pd0 = vf.tool("inspect_texture", name="depthtex0", x=x, y=y, samples=1)
            pd1 = vf.tool("inspect_texture", name="depthtex1", x=x, y=y, samples=1)
            v0 = p0.get("requestedPixel", {}).get("value", [])
            v2 = p2.get("requestedPixel", {}).get("value", [])
            v13 = p13.get("requestedPixel", {}).get("value", [])
            v7 = p7.get("requestedPixel", {}).get("value", [])
            vd0 = pd0.get("requestedPixel", {}).get("value", [])
            vd1 = pd1.get("requestedPixel", {}).get("value", [])
            c709 = mat3_mul(REC2020_TO_709, (v0[0], v0[1], v0[2])) if len(v0) >= 3 else (0, 0, 0)
            s0 = f"({c709[0]:+.3f},{c709[1]:+.3f},{c709[2]:+.3f})"
            s2 = f"({v2[0]:.3f},{v2[1]:.3f},{v2[2]:.3f},a={v2[3]:.2f})" if len(v2) >= 4 else str(v2)
            s13 = f"({v13[0]:.3f},{v13[1]:.3f},{v13[2]:.3f},a={v13[3]:.2f})" if len(v13) >= 4 else str(v13)
            s7 = f"({v7[2]:.3f},{v7[3]:.0f})" if len(v7) >= 4 else str(v7)
            sd = f"{vd0[0]:.5f}/{vd1[0]:.5f}" if (len(vd0) >= 1 and len(vd1) >= 1) else "?"
            print(f"{frac:5.2f} {x:5d} | {s0:<24} | {s2:<24} | {s13:<26} | {s7:<14} | {sd}")
        return

    vox = vf.tool("inspect_texture", name="voxel_img", voxelSummary=True)
    print("voxel_img summary:", json.dumps(vox.get("voxelSummary", vox), indent=2)[:2000])

    c0 = vf.tool("inspect_texture", name="colortex0", samples=4096)
    p0_sample = vf.tool("inspect_texture", name="colortex0", x=w // 2, y=h // 2)
    print("Sample inspect_texture response keys:", list(p0_sample.keys()))
    print("Sample response:", json.dumps(p0_sample, indent=2)[:600])

    # Decode stained glass block IDs from voxel_img histogram
    hist = vox.get("voxelSummary", vox).get("histogram", [])
    glass_counts = {}
    for entry in hist:
        payload = int(entry["id"])
        bid = (payload >> 24) & 0x7F
        if bid == 80 or (81 <= bid <= 96) or bid == 99:
            name = "clear_glass" if bid == 80 else ("tinted_glass" if bid == 99 else GLASS_NAMES[bid - 81])
            glass_counts[f"{bid}:{name}"] = glass_counts.get(f"{bid}:{name}", 0) + int(entry["count"])
    print("\nGlass voxels in live scene:", json.dumps(glass_counts, indent=2))

    # Probe vertical strip across the wall & ceiling glass at x = w//2
    print("\n--- Vertical strip at x = w/2 (y from bottom=0.15h to top=0.95h) ---")
    print(f"{'y/h':>5} {'y_px':>5} | {'colortex0 (709)':<24} | {'colortex2 (filter)':<24} | {'colortex13 (transl)':<26} | {'c7.z,w (refl)':<14} | {'d0 / d1'}")
    x = w // 2
    for frac in [0.15, 0.25, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        y = int(h * frac)
        p0 = vf.tool("inspect_texture", name="colortex0", x=x, y=y, samples=1)
        p2 = vf.tool("inspect_texture", name="colortex2", x=x, y=y, samples=1)
        p13 = vf.tool("inspect_texture", name="colortex13", x=x, y=y, samples=1)
        p7 = vf.tool("inspect_texture", name="colortex7", x=x, y=y, samples=1)
        pd0 = vf.tool("inspect_texture", name="depthtex0", x=x, y=y, samples=1)
        pd1 = vf.tool("inspect_texture", name="depthtex1", x=x, y=y, samples=1)
        v0 = p0.get("requestedPixel", {}).get("value", [])
        v2 = p2.get("requestedPixel", {}).get("value", [])
        v13 = p13.get("requestedPixel", {}).get("value", [])
        v7 = p7.get("requestedPixel", {}).get("value", [])
        vd0 = pd0.get("requestedPixel", {}).get("value", [])
        vd1 = pd1.get("requestedPixel", {}).get("value", [])
        if isinstance(v0, list) and len(v0) >= 3:
            c709 = mat3_mul(REC2020_TO_709, (v0[0], v0[1], v0[2]))
            s0 = f"({c709[0]:+.3f},{c709[1]:+.3f},{c709[2]:+.3f})"
        else:
            s0 = str(v0)
        s2 = f"({v2[0]:.3f},{v2[1]:.3f},{v2[2]:.3f},a={v2[3]:.2f})" if len(v2) >= 4 else str(v2)
        s13 = f"({v13[0]:.3f},{v13[1]:.3f},{v13[2]:.3f},a={v13[3]:.2f})" if len(v13) >= 4 else str(v13)
        s7 = f"({v7[2]:.3f},{v7[3]:.0f})" if len(v7) >= 4 else str(v7)
        sd = f"{vd0[0]:.5f}/{vd1[0]:.5f}" if (len(vd0) >= 1 and len(vd1) >= 1) else "?"
        print(f"{frac:5.2f} {y:5d} | {s0:<24} | {s2:<24} | {s13:<26} | {s7:<14} | {sd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--row", type=int, default=None, help="Probe horizontal strip at pixel y (OpenGL bottom-up)")
    args = ap.parse_args()
    if args.row is None:
        offline_stack_audit()
    if not args.offline_only:
        try:
            live_scene_audit(row_y=args.row)
        except Exception as e:
            print(f"Live scene audit skipped: {e}")


if __name__ == "__main__":
    main()
