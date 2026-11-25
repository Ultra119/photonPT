#!/usr/bin/env python3
"""Sanity-check the deterministic 32-bit voxel payload used by voxel_storage.glsl."""
import math
import random

MASK = 0xFFFFFFFF

# Dual 32-bit layout must match shaders/include/lighting/voxel/voxel_storage.glsl:
#
# Non-emitter (bit 31 == 0), merged via imageAtomicMax():
#   bits  0..14 : albedo RGB555
#   bits 15..16 : block light (2 bits, 0..3)
#   bits 17..18 : face priority (2 bits: 0=bottom, 1=side, 2=top)
#   bits 19..22 : shape class (4 bits)
#   bit  23     : translucent flag
#   bits 24..30 : block ID (7 bits, 0..127)
#   bit  31     : 0
#
# Emitter (bit 31 == 1), merged via imageAtomicCompSwap() per-axis min/max:
#   bits  0..11 : quantized lo.xyz (3 x 4 bits, 0..15 -> 0/16 .. 15/16)
#   bits 12..23 : quantized hi.xyz - 1 (3 x 4 bits, 0..15 -> 1/16 .. 16/16)
#   bits 24..30 : block ID (7 bits, 0..127)
#   bit  31     : 1

def pack_emitter_aabb(qlo, qhi_m1):
    return (
        (qlo[0] & 0xF)
        | ((qlo[1] & 0xF) << 4)
        | ((qlo[2] & 0xF) << 8)
        | ((qhi_m1[0] & 0xF) << 12)
        | ((qhi_m1[1] & 0xF) << 16)
        | ((qhi_m1[2] & 0xF) << 20)
    )

def quantize_vertex(local_v):
    qlo, qhi_m1 = [], []
    for c in local_v:
        s = min(max(c, 0.0), 1.0) * 16.0
        qlo.append(min(15, max(0, math.floor(s + 0.02))))
        qhi_m1.append(min(15, max(0, math.ceil(s - 0.02) - 1)))
    return qlo, qhi_m1

def merge_emitter_vertex(cur, bid, local_v):
    v_lo, v_hi = quantize_vertex(local_v)
    hdr = (1 << 31) | ((bid & 0x7F) << 24)
    if (cur >> 31) == 0:
        return (hdr | pack_emitter_aabb(v_lo, v_hi)) & MASK
    cur_lo = [cur & 0xF, (cur >> 4) & 0xF, (cur >> 8) & 0xF]
    cur_hi = [(cur >> 12) & 0xF, (cur >> 16) & 0xF, (cur >> 20) & 0xF]
    m_lo = [min(a, b) for a, b in zip(cur_lo, v_lo)]
    m_hi = [max(a, b) for a, b in zip(cur_hi, v_hi)]
    merged_hdr = max(cur & 0xFF000000, hdr)
    return (merged_hdr | pack_emitter_aabb(m_lo, m_hi)) & MASK

def unpack_emitter_box(p):
    if (p >> 31) == 0:
        return [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    qlo = [p & 0xF, (p >> 4) & 0xF, (p >> 8) & 0xF]
    qhi_m1 = [(p >> 12) & 0xF, (p >> 16) & 0xF, (p >> 20) & 0xF]
    qhi = [max(h + 1, l + 1) for l, h in zip(qlo, qhi_m1)]
    return [l / 16.0 for l in qlo], [h / 16.0 for h in qhi]

def pack(bid, bl, shape, rgb, trans, emit, face_prio=1):
    q = [min(31, max(0, int(c * 31 + 0.5))) for c in rgb]
    color = q[0] | (q[1] << 5) | (q[2] << 10)
    b = min(3, max(0, int(bl * 3 + 0.5)))
    fp = face_prio & 0x3
    s = shape & 0xF
    t_bit = 1 if trans else 0
    e_bit = 1 if emit else 0
    return (
        color
        | (b << 15)
        | (fp << 17)
        | (s << 19)
        | (t_bit << 23)
        | ((bid & 0x7F) << 24)
        | (e_bit << 31)
    ) & MASK

def unpack(p):
    return {
        "color": [(p & 31) / 31, ((p >> 5) & 31) / 31, ((p >> 10) & 31) / 31],
        "bl": ((p >> 15) & 0x3) / 3,
        "face_prio": (p >> 17) & 0x3,
        "shape": (p >> 19) & 0xF,
        "trans": bool((p >> 23) & 1),
        "id": (p >> 24) & 0x7F,
        "emit": bool((p >> 31) & 1),
    }

def main():
    rng = random.Random(129519)
    for _ in range(1000):
        bid = rng.randint(0, 127)
        bl = rng.random()
        shape = rng.randint(0, 15)
        rgb = [rng.random() for _ in range(3)]
        trans, emit = rng.random() < 0.5, rng.random() < 0.5
        fp = rng.randint(0, 3)
        u = unpack(pack(bid, bl, shape, rgb, trans, emit, fp))
        assert u["id"] == bid
        assert u["shape"] == shape
        assert u["face_prio"] == fp
        assert abs(u["bl"] - bl) <= 1 / 6 + 1e-9
        assert all(abs(a - b) <= 1 / 62 + 1e-9 for a, b in zip(u["color"], rgb))
        assert u["trans"] == trans
        assert u["emit"] == emit

    # 1. Emitters (e.g. torch ID 36) strictly beat high-ID non-emitters (e.g. generic 111, slab 113)
    air = 0
    torch = pack(36, 1.0, 7, [1.0, 0.6, 0.3], False, True, face_prio=1)
    slab_non_emit = pack(113, 0.0, 2, [1.0, 1.0, 1.0], False, False, face_prio=2)
    assert max(air, torch, slab_non_emit) == torch

    # 2. On grass_block (same ID & shape), green top face beats brown dirt side/bottom even when dirt has more blue
    grass_top = pack(111, 0.0, 0, [0.08, 0.16, 0.03], False, False, face_prio=2)
    dirt_side = pack(111, 0.0, 0, [0.24, 0.12, 0.06], False, False, face_prio=1)
    dirt_bottom = pack(111, 0.0, 0, [0.24, 0.12, 0.06], False, False, face_prio=0)
    assert max(grass_top, dirt_side, dirt_bottom) == grass_top

    # 3. On an unlisted top slab, the bottom face's SLAB_TOP shape (2) beats the top face's fallback CUBE (0)
    slab_top_quad = pack(111, 0.0, 0, [0.5, 0.5, 0.5], False, False, face_prio=2)
    slab_bottom_quad = pack(111, 0.0, 2, [0.5, 0.5, 0.5], False, False, face_prio=0)
    assert max(slab_top_quad, slab_bottom_quad) == slab_bottom_quad

    # 4. Live emitter AABB merge & unpack: order-independent exact 1/16th bounds
    cases = [
        # Standing torch: [7, 0, 7]..[9, 10, 9]
        (114, [(7/16, 0.0, 7/16), (9/16, 0.0, 9/16), (7/16, 10/16, 9/16), (9/16, 10/16, 7/16)],
         [7/16, 0.0, 7/16], [9/16, 10/16, 9/16]),
        # Full cube: [0, 0, 0]..[16, 16, 16]
        (35, [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        # Recessed ceiling glowstone (only bottom face y=0 exposed): [0, 0, 0]..[16, 1, 16]
        (35, [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (0.0, 0.0, 1.0)],
         [0.0, 0.0, 0.0], [1.0, 1/16, 1.0]),
        # Glow lichen flush on east wall (x = 15.9/16): [15, 0, 0]..[16, 16, 16]
        (34, [(15.9/16, 0.0, 0.0), (15.9/16, 1.0, 1.0)], [15/16, 0.0, 0.0], [1.0, 1.0, 1.0]),
        # Glow lichen flush on west wall (x = 0.1/16): [0, 0, 0]..[1, 16, 16]
        (34, [(0.1/16, 0.0, 0.0), (0.1/16, 1.0, 1.0)], [0.0, 0.0, 0.0], [1/16, 1.0, 1.0]),
        # Degenerate interior vertical plane (x = 8/16): non-degenerate [8, 0, 0]..[9, 16, 16]
        (40, [(0.5, 0.0, 0.0), (0.5, 1.0, 1.0)], [0.5, 0.0, 0.0], [9/16, 1.0, 1.0]),
    ]
    for bid, verts, exp_lo, exp_hi in cases:
        cur = 0
        for v in verts:
            cur = merge_emitter_vertex(cur, bid, v)
        lo, hi = unpack_emitter_box(cur)
        assert lo == exp_lo and hi == exp_hi, (bid, lo, hi, exp_lo, exp_hi)
        # Reversed insertion order must produce the identical word.
        cur_rev = 0
        for v in reversed(verts):
            cur_rev = merge_emitter_vertex(cur_rev, bid, v)
        assert cur_rev == cur, (bid, hex(cur), hex(cur_rev))
        # Emitter strictly beats any non-emitter under imageAtomicMax.
        assert max(cur, slab_non_emit) == cur

    print("1000 randomized voxel pack/unpack round trips OK; emitter AABB merge & priority OK")

if __name__ == "__main__":
    main()
