#!/usr/bin/env python3
"""Binary bisect for spilled water black flicker via raw HDR buffer dumps."""

import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from viewfinder_benchmark import Viewfinder


def dump_f32(vf: Viewfinder, name: str):
    r = vf.tool("dump_texture", name=name, format="raw")
    p = Path(r.get("filePath") or r.get("path"))
    w, h = int(r["width"]), int(r["height"])
    raw = p.read_bytes()
    # Infer dtype & channels from byte size
    n_px = w * h
    b_per_px = len(raw) // n_px
    if b_per_px == 16:
        arr = np.frombuffer(raw, dtype=np.float32).reshape(h, w, 4)
    elif b_per_px == 12:
        arr = np.frombuffer(raw, dtype=np.float32).reshape(h, w, 3)
    elif b_per_px == 8:
        arr = np.frombuffer(raw, dtype=np.float16).reshape(h, w, 4).astype(np.float32)
    else:
        raise ValueError(f"{name}: unexpected {b_per_px} B/px ({len(raw)} bytes for {w}x{h}), keys={list(r.keys())}")
    return arr, r


def main():
    vf = Viewfinder()
    c13_frames = []
    c7_frames = []
    c0_frames = []
    for f in range(6):
        c7, r7 = dump_f32(vf, "colortex7")
        c13, r13 = dump_f32(vf, "colortex13")
        c0, r0 = dump_f32(vf, "colortex5")
        c7_frames.append(c7)
        c13_frames.append(c13)
        c0_frames.append(c0)
        time.sleep(0.03)

    h, w, _ = c13_frames[0].shape
    print(f"Captured 6 frames at {w}x{h} (c7={r7.get('formatName')}, c13={r13.get('formatName')}, c0={r0.get('formatName')})")

    c7_stack = np.stack(c7_frames, axis=0)   # (6, H, W, 4)
    c13_stack = np.stack(c13_frames, axis=0) # (6, H, W, 4)
    c0_stack = np.stack(c0_frames, axis=0)   # (6, H, W, C)

    # Water pixels: c7.z > 0.01 on at least 1 frame AND water bit (bit 10) set
    meta_max = np.max(c7_stack[..., 3], axis=0)
    water_mask = (np.max(c7_stack[..., 2], axis=0) > 0.01) & (meta_max >= 1024.0)
    n_water = int(water_mask.sum())
    print(f"Total water pixels: {n_water}")
    if n_water == 0:
        return

    lum13 = 0.2627 * c13_stack[..., 0] + 0.6780 * c13_stack[..., 1] + 0.0593 * c13_stack[..., 2]
    lum0 = 0.2627 * c0_stack[..., 0] + 0.6780 * c0_stack[..., 1] + 0.0593 * c0_stack[..., 2]
    w7 = c7_stack[..., 2]

    # Check if c7.z itself flickers to 0 on water pixels!
    c7_drop = water_mask & (np.min(w7, axis=0) < 0.005) & (np.max(w7, axis=0) > 0.03)
    # Check if c13 drops near black while c7.z stays > 0.03!
    c13_black = water_mask & (np.min(w7, axis=0) > 0.03) & (np.min(lum13, axis=0) < 0.015) & (np.max(lum13, axis=0) > 0.06)
    # Check large temporal swings in c13 (ratio > 5x) while c7 stays present
    c13_swing = water_mask & (np.min(w7, axis=0) > 0.03) & (np.max(lum13, axis=0) > 5.0 * np.maximum(np.min(lum13, axis=0), 1e-4)) & (np.max(lum13, axis=0) > 0.08)
    # Check c0 drops near black (< 0.01)
    c0_black = water_mask & (np.min(lum0, axis=0) < 0.01) & (np.max(lum0, axis=0) > 0.04)

    print(f"c7.z drops to 0: {int(c7_drop.sum())} px")
    print(f"c13 drops <0.015 (while c7 valid): {int(c13_black.sum())} px")
    print(f"c13 swings >5x (while c7 valid): {int(c13_swing.sum())} px")
    print(f"c0 drops <0.01: {int(c0_black.sum())} px")

    for label, mask in [("c7_drop", c7_drop), ("c13_black", c13_black), ("c13_swing", c13_swing), ("c0_black", c0_black)]:
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            continue
        print(f"\n=== {label}: {len(xs)} px, x=[{xs.min()}..{xs.max()}], y=[{ys.min()}..{ys.max()}] ===")
        # Show 5 representative pixels across the bounding box
        order = np.linspace(0, len(xs) - 1, min(5, len(xs)), dtype=int)
        for idx in order:
            x, y = int(xs[idx]), int(ys[idx])
            print(f"  px ({x},{y}):")
            for f in range(6):
                v7 = c7_stack[f, y, x]
                v13 = c13_stack[f, y, x]
                v0 = c0_stack[f, y, x]
                print(
                    f"    f={f}: c7=({v7[0]:.3f},{v7[1]:.3f},w={v7[2]:.3f},m={v7[3]:.0f}) "
                    f"c13=({v13[0]:.3f},{v13[1]:.3f},{v13[2]:.3f},a={v13[3]:.3f}) "
                    f"c0=({v0[0]:.3f},{v0[1]:.3f},{v0[2]:.3f})"
                )


if __name__ == "__main__":
    main()
