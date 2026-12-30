#!/usr/bin/env python3
"""Live WorldCache (bufferObject.1) & FaceCache (bufferObject.7) SSBO audit."""

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from viewfinder_benchmark import Viewfinder


def unpack_f16_pair(u: int):
    return struct.unpack("<ee", struct.pack("<I", u))


def main():
    vf = Viewfinder()
    dump = vf.tool("dump_ssbo", index=1)
    p_str = dump.get("filePath") or dump.get("path") or dump.get("file") or dump.get("outputPath")
    if not p_str:
        print("dump_ssbo keys:", dump)
        return
    path = Path(p_str)
    raw = path.read_bytes()
    n_slots = min(65536, len(raw) // 32)
    print(f"bufferObject.1: {len(raw)} bytes ({n_slots} slots) from {path}")

    occupied = 0
    bright = []
    stale_hist = {"0": 0, "1..60": 0, "61..600": 0, "601..3000": 0, ">3000": 0}
    age_zero = 0
    reset_armed = 0
    for i in range(n_slots):
        w0x, w0y, w0z, w0w, w1x, w1y, w1z, w1w = struct.unpack_from("<8I", raw, i * 32)
        if w0x == 0:
            continue
        stale_v = w0y & 0xFFFF
        occupied += 1
        r, g = unpack_f16_pair(w0z)
        b, age = unpack_f16_pair(w0w)
        lum = 0.2627 * r + 0.6780 * g + 0.0593 * b
        if stale_v == 0:
            stale_hist["0"] += 1
        elif stale_v <= 60:
            stale_hist["1..60"] += 1
        elif stale_v <= 600:
            stale_hist["61..600"] += 1
        elif stale_v <= 3000:
            stale_hist["601..3000"] += 1
        else:
            stale_hist[">3000"] += 1
        if age < 1.0:
            age_zero += 1
        if (w1w & (1 << 30)) != 0:
            reset_armed += 1
        if lum > 0.002:
            bright.append((lum, i, stale_v, age, (r, g, b), w1w & 0x3FFFFFFF, (w1w >> 30) & 1))

    bright.sort(reverse=True)
    print(f"Occupied: {occupied} | Bright (lum>0.002): {len(bright)} | age<1: {age_zero} | reset_armed: {reset_armed}")
    print(f"Stale histogram: {stale_hist}")
    print("\nTop 25 brightest WorldCache slots:")
    print(f"{'slot':>6} | {'lum':>8} | {'stale':>6} | {'age':>5} | {'RGB (Rec.2020)':<28} | {'cnt':>5} | rst")
    for lum, idx, stale, age, rgb, cnt, rst in bright[:25]:
        print(f"{idx:6d} | {lum:8.4f} | {stale:6d} | {age:5.1f} | ({rgb[0]:.4f},{rgb[1]:.4f},{rgb[2]:.4f}) | {cnt:5d} | {rst}")

    # Also check how many bright slots have stale == 0 (actively updated!) vs stale > 0 (frozen off-screen!)
    b_active = sum(1 for x in bright if x[2] == 0)
    b_frozen = sum(1 for x in bright if x[2] > 0)
    b_faint_active = sum(1 for x in bright if x[2] == 0 and x[0] < 0.08)
    print(f"\nBright slots: active(stale==0)={b_active} (faint<0.08: {b_faint_active}), frozen(stale>0)={b_frozen}")

    # Check emitter index (bufferObject.4) and colortex0 stats in the closed box
    em_ssbo = vf.tool("inspect_ssbo", index=4, offset=0, lengthBytes=256)
    print("\nEmitter index (bufferObject.4) preview:", str(em_ssbo.get("preview", ""))[:200])
    c0 = vf.tool("inspect_texture", name="colortex0", samples=4096)
    print("colortex0 channels:", c0.get("channels"))
    # Check bufferObject.7 for any lingering emitter slots
    d7 = vf.tool("dump_ssbo", index=7)
    p7 = Path(d7.get("filePath") or d7.get("path"))
    raw7 = p7.read_bytes()
    em7 = 0
    occ7 = 0
    for i in range(len(raw7) // 32):
        w0x, w0y, w0z, w0w, w1x, w1y, w1z, w1w = struct.unpack_from("<8I", raw7, i * 32)
        if w0x == 0:
            continue
        occ7 += 1
        if (w0z >> 31) != 0:
            em7 += 1
    print(f"bufferObject.7 (FaceCache): occupied={occ7}, emitter_slots={em7}")


if __name__ == "__main__":
    main()
