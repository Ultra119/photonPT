#!/usr/bin/env python3
"""Sanity-check the deterministic 32-bit voxel payload used by voxel_storage.glsl."""
import random

MASK = 0xFFFFFFFF

# Layout must match shaders/include/lighting/voxel/voxel_storage.glsl:
#   bits  0..14 : albedo RGB555
#   bits 15..16 : block light (2 bits, 0..3)
#   bits 17..18 : face priority (2 bits: 0=bottom, 1=side, 2=top)
#   bits 19..22 : shape class (4 bits: cube, slab-b, slab-t, stairs, pane,
#                  plant, glass, other, cover)
#   bit  23     : translucent flag
#   bits 24..30 : block ID (7 bits, 0..127)
#   bit  31     : emitter flag
#
# imageAtomicMax() compares this unsigned integer, so emitters (bit 31) always
# beat non-emitters, air (0) loses to any solid voxel, non-cube slab shapes
# beat fallback cubes on the same block, and upward-facing surfaces beat side
# and bottom dirt faces on the same block.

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

    print("1000 randomized voxel pack/unpack round trips OK; emitter & grass-top atomic priority OK")

if __name__ == "__main__":
    main()
