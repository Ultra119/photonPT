#!/usr/bin/env python3
"""Inspect live SSBO6 froxel fog per-Z-slice mean, spatial noise (std/Laplacian), and temporal delta."""

import math
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from viewfinder_benchmark import Viewfinder  # noqa: E402


def froxel_u_to_z(u: float, z_far: float, bias: float = 1.5) -> float:
    z_scale = math.log2(1.0 + max(z_far, 1.0) / bias)
    return bias * (2.0 ** (u * z_scale) - 1.0)


def main() -> int:
    vf = Viewfinder()
    hdr = [int(x) for x in vf.tool("inspect_ssbo", index=6, offsetBytes=0, lengthBytes=24).get("preview", {}).get("uint32", [])]
    frame_c, eye_w, z_far_bits, dim_tag, taau_bits, qual = hdr
    z_far = struct.unpack("<f", struct.pack("<I", z_far_bits))[0]
    dims = {0: (96, 56, 48), 1: (128, 72, 48), 2: (160, 92, 64), 3: (240, 136, 96)}[qual]
    fx, fy, fz = dims
    print(f"Froxel SSBO6: frame={frame_c}, eye_w={eye_w}, z_far={z_far:.1f}, dim={fx}x{fy}x{fz}, qual={qual}")

    res = vf.tool("dump_ssbo", index=6)
    raw = Path(res["path"]).read_bytes()
    froxel_count = fx * fy * fz
    bank_words = froxel_count * 3
    u32 = np.frombuffer(raw, dtype=np.uint32, offset=64)

    curr_bank = (frame_c & 1) * bank_words
    prev_bank = ((frame_c ^ 1) & 1) * bank_words
    integ_bank = 2 * bank_words

    bx, by, bz = fx // 4, fy // 4, fz // 4

    def unpack_bank(offset: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
        sl = u32[offset : offset + bank_words].reshape(bz, by, bx, 4, 4, 4, 3)
        # Reorder to (fz, fy, fx, 3)
        # brick local_id = x | (y << 2) | (z << 4) -> shape (bz, by, bx, lz, ly, lx, 3)
        words = sl.transpose(0, 3, 1, 4, 2, 5, 6).reshape(fz, fy, fx, 3)
        f16 = words.view(np.float16).astype(np.float32).reshape(fz, fy, fx, 6)
        return f16[..., 0:3] / scale, f16[..., 3:6] / scale

    sc_c, ext_c = unpack_bank(curr_bank, 1024.0)
    sc_p, _ = unpack_bank(prev_bank, 1024.0)
    sc_i, tr_i = unpack_bank(integ_bank, 16.0)

    # Measure full-screen (all rows) and p95 spatial/temporal noise per Z slice
    print("\n  z  |  z_lo..z_hi (m)  |   dz  | local_Y  | p95_hf% | temp_d% | p95_td% | ext_Y  | integ_hf% | p95_ihf%")
    for z in range(fz):
        zl = froxel_u_to_z(z / fz, z_far)
        zh = froxel_u_to_z((z + 1) / fz, z_far)
        lc = 0.2627 * sc_c[z, :, :, 0] + 0.6780 * sc_c[z, :, :, 1] + 0.0593 * sc_c[z, :, :, 2]
        lp = 0.2627 * sc_p[z, :, :, 0] + 0.6780 * sc_p[z, :, :, 1] + 0.0593 * sc_p[z, :, :, 2]
        ex = ext_c[z].mean()
        ic = 0.2627 * sc_i[z, :, :, 0] + 0.6780 * sc_i[z, :, :, 1] + 0.0593 * sc_i[z, :, :, 2]

        nb = 0.25 * (lc[1:-1, :-2] + lc[1:-1, 2:] + lc[:-2, 1:-1] + lc[2:, 1:-1])
        hf_map = np.abs(lc[1:-1, 1:-1] - nb)
        mean_l = max(lc.mean(), 1e-7)
        p95_hf = (np.percentile(hf_map, 95) / mean_l) * 100.0
        td_map = np.abs(lc - lp)
        temp_d = (td_map.mean() / mean_l) * 100.0
        p95_td = (np.percentile(td_map, 95) / mean_l) * 100.0

        nb_i = 0.25 * (ic[1:-1, :-2] + ic[1:-1, 2:] + ic[:-2, 1:-1] + ic[2:, 1:-1])
        ihf_map = np.abs(ic[1:-1, 1:-1] - nb_i)
        mean_i = max(ic.mean(), 1e-7)
        ihf = (ihf_map.mean() / mean_i) * 100.0
        p95_ihf = (np.percentile(ihf_map, 95) / mean_i) * 100.0
        if z % 2 == 0 or (zl >= 40.0 and zl <= 140.0):
            print(
                f" {z:2d}  | {zl:6.1f}..{zh:6.1f}  | {zh-zl:5.2f} | {mean_l:8.5f} | "
                f"{p95_hf:6.1f}% | {temp_d:6.1f}% | {p95_td:6.1f}% | {ex:6.4f} | {ihf:8.2f}% | {p95_ihf:7.2f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
