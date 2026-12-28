#!/usr/bin/env python3
"""Scan live Minecraft Vulkan colortex9/10 across near & far clouds and inspect SSBO5 coarse cache."""

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from viewfinder_benchmark import Viewfinder


def main():
    vf = Viewfinder()
    if "--edge" in sys.argv:
        # Fine scan across a distant cloud silhouette edge in colortex9/10/11
        meta9 = vf.tool("inspect_texture", name="colortex9", samples=64)
        w9, h9 = int(meta9.get("width", 960)), int(meta9.get("height", 503))
        meta11 = vf.tool("inspect_texture", name="colortex11", samples=64)
        w11, h11 = int(meta11.get("width", 1920)), int(meta11.get("height", 1006))
        x_frac = float(sys.argv[sys.argv.index("--edge") + 1]) if len(sys.argv) > sys.argv.index("--edge") + 1 else 0.36
        y0 = float(sys.argv[sys.argv.index("--edge") + 2]) if len(sys.argv) > sys.argv.index("--edge") + 2 else 0.45
        y1 = float(sys.argv[sys.argv.index("--edge") + 3]) if len(sys.argv) > sys.argv.index("--edge") + 3 else 0.62
        n = 30
        print(f"=== EDGE PROFILE x={x_frac:.3f} y={y0:.3f}..{y1:.3f} (c9={w9}x{h9}, c11={w11}x{h11}) ===")
        print("  y_f   | c10_dist(blk) | c11_T | c11_Y  B/R  | c5_RGB (final HDR)      | c5_Y   B/R")
        for i in range(n + 1):
            yf = y0 + (y1 - y0) * (i / n)
            p10 = vf.tool("inspect_texture", name="colortex10", x=int(x_frac * w9), y=int(yf * h9)).get("requestedPixel", {}).get("value", [60000,0])
            p11 = vf.tool("inspect_texture", name="colortex11", x=int(x_frac * w11), y=int(yf * h11)).get("requestedPixel", {}).get("value", [0,0,0,1])
            p5 = vf.tool("inspect_texture", name="colortex5", x=int(x_frac * w11), y=int(yf * h11)).get("requestedPixel", {}).get("value", [0,0,0,1])
            lum11 = 0.2627 * p11[0] + 0.6780 * p11[1] + 0.0593 * p11[2]
            br11 = p11[2] / max(p11[0], 1e-4)
            lum5 = 0.2627 * p5[0] + 0.6780 * p5[1] + 0.0593 * p5[2]
            br5 = p5[2] / max(p5[0], 1e-4)
            tag = "VOL" if p10[0] < 0 else "UPP"
            print(f"  {yf:.3f} | {tag} {abs(p10[0]):7.1f} | {p11[3]:5.3f} | {lum11:5.3f} {br11:4.2f} | {p5[0]:6.3f} {p5[1]:6.3f} {p5[2]:6.3f} | {lum5:5.3f} {br5:4.2f}")
        return

    # 1. Check SSBO5 coarse_saved stats (65536 uvec4 starting at offset 64)
    # Sample center slice z=4 (around mid-cloud height)
    z = 4
    off = 64 + z * 4096 * 16
    res = vf.tool("inspect_ssbo", index=5, offsetBytes=off, lengthBytes=4096)
    u32 = [int(x) for x in res.get("preview", {}).get("uint32", [])]
    # Unpack half2x16 pairs: each voxel is 4 uint32: (fx,fy), (fz,fw), (mx,my), (mz,mw)
    import numpy as np
    arr = np.array(u32, dtype=np.uint32).view(np.float16).astype(np.float32).reshape(-1, 8)
    valid = arr[:, 3] > 1e-4
    print(f"=== SSBO5 coarse z={z} (first 256 voxels): valid={valid.sum()}/{len(arr)} ===")
    if valid.any():
        w = arr[valid, 3:4]
        beam = arr[valid, 0:1] / w
        msun = arr[valid, 1:2] / w
        skyz = arr[valid, 2:3] / w
        print(f"  beam: p10={np.percentile(beam,10):.3f} p50={np.median(beam):.3f} p90={np.percentile(beam,90):.3f}")
        print(f"  msun: p10={np.percentile(msun,10):.3f} p50={np.median(msun):.3f} p90={np.percentile(msun,90):.3f}")
        print(f"  skyz: p10={np.percentile(skyz,10):.3f} p50={np.median(skyz):.3f} p90={np.percentile(skyz,90):.3f}")

    # 2. Check Fine cache (cloud_light_a_sampler) slice z=6
    f_slice = vf.tool("inspect_texture", name="cloud_light_a_sampler", axis="Z", slice=6, samples=2048)
    print("\n=== Fine cache cloud_light_a_sampler z=6 ===")
    for ch in f_slice.get("channels", []):
        print(f"  ch{int(ch['index'])}: min={ch['min']:.4f} avg={ch['avg']:.4f} max={ch['max']:.4f}")

    # 3. Dense scan across distant cloud band (y=0.46..0.58) vs near clouds (y=0.64..0.78)
    meta9 = vf.tool("inspect_texture", name="colortex9", samples=64)
    w9, h9 = int(meta9.get("width", 960)), int(meta9.get("height", 503))
    print(f"\n=== DENSE DISTANT CLOUD BAND SCAN (colortex9={w9}x{h9}) ===")
    print("  (y=0.50..0.58 = distant clouds, y=0.64..0.76 = near clouds)")
    for y_frac in (0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.66, 0.72):
        row = []
        for x_frac in (0.12, 0.24, 0.36, 0.48, 0.60, 0.74, 0.86):
            x9, y9 = int(x_frac * w9), int(y_frac * h9)
            p9 = vf.tool("inspect_texture", name="colortex9", x=x9, y=y9).get("requestedPixel", {}).get("value", [0,0,0,1])
            p10 = vf.tool("inspect_texture", name="colortex10", x=x9, y=y9).get("requestedPixel", {}).get("value", [60000,0])
            op = 1.0 - p9[3]
            if op > 0.5 and p10[0] < 0:
                dist_km = abs(p10[0]) / 1000.0
                lum = 0.2627 * p9[0] + 0.6780 * p9[1] + 0.0593 * p9[2]
                br = p9[2] / max(p9[0], 1e-4)
                row.append(f"x={x_frac:.2f}:{dist_km:4.1f}k Y={lum:4.2f} B/R={br:4.2f}")
            else:
                row.append(f"x={x_frac:.2f}:  sky (op={op:.2f})")
        print(f"y={y_frac:.2f} | " + " | ".join(row))


if __name__ == "__main__":
    main()
