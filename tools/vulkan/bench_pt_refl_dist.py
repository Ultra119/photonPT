"""Offline GPU benchmark for PT Reflections (`deferred4_a.csh`) distance: 56 vs 96 blocks.

Compiles the real `/world0/deferred4_a.csh` compute shader via `check.py` and
runs hardware `GL_TIME_ELAPSED` dispatches at 1920x1080 on the local GPU
(`PHOTON_GPU=1 ./venv/bin/python tools/vulkan/bench_pt_refl_dist.py`) across
3 deterministic scenes using A-B-A ordering (`56 -> 96 -> 56`) to eliminate
external Minecraft/CPU/VSync variance.
"""

import math
import os
import re
import struct
import sys
import time
from pathlib import Path
from statistics import median

import moderngl as gl
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "shadercheck"))
sys.path.insert(0, str(ROOT / "tools" / "vulkan"))
import check
from vk_diag import gpu_telemetry

W, H = 1920, 1080
VOX_XZ, VOX_Y = 256, 128


def pack_unorm_2x8(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ia = np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint32)
    ib = np.clip(np.rint(b * 255.0), 0, 255).astype(np.uint32)
    return ((ia | (ib << 8)).astype(np.float32)) / 65535.0


def encode_oct(nx: np.ndarray, ny: np.ndarray, nz: np.ndarray):
    inv_l1 = 1.0 / np.maximum(np.abs(nx) + np.abs(ny) + np.abs(nz), 1e-6)
    px = nx * inv_l1
    py = ny * inv_l1
    pz = nz * inv_l1
    mask = pz < 0.0
    ox = np.where(mask, (1.0 - np.abs(py)) * np.where(px >= 0.0, 1.0, -1.0), px)
    oy = np.where(mask, (1.0 - np.abs(px)) * np.where(py >= 0.0, 1.0, -1.0), py)
    return np.clip(ox * 0.5 + 0.5, 0.0, 1.0), np.clip(oy * 0.5 + 0.5, 0.0, 1.0)


def build_perspective(fov_deg=70.0, aspect=W / H, near=0.05, far=512.0):
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -(2.0 * far * near) / (far - near)
    proj[3, 2] = -1.0
    return proj


def build_voxel_world():
    """256x128x256 synthetic voxel world: ground at y=60, scattered buildings/pillars."""
    vox = np.zeros((VOX_XZ, VOX_Y, VOX_XZ), dtype=np.uint32)  # Z, Y, X in GL texture3d
    # Ground plane at y=60 (stone ID=103u, mid-grey RGB555)
    solid_stone = (103 << 24) | (2 << 17) | (12 | (12 << 5) | (12 << 10))
    solid_wood = (29 << 24) | (1 << 17) | (16 | (11 << 5) | (6 << 10))
    solid_gold = (12 << 24) | (1 << 17) | (28 | (22 << 5) | (6 << 10))
    vox[:, 60, :] = solid_stone

    # Scattered buildings/towers at distances 12..85 around camera (128, 64, 128)
    rng = np.random.default_rng(42)
    for _ in range(42):
        bx = int(rng.integers(32, 224))
        bz = int(rng.integers(32, 224))
        if abs(bx - 128) < 10 and abs(bz - 128) < 10:
            continue
        bw = int(rng.integers(4, 12))
        bd = int(rng.integers(4, 12))
        bh = int(rng.integers(6, 20))
        mat = solid_gold if rng.random() < 0.25 else solid_wood
        vox[bz : bz + bd, 61 : 61 + bh, bx : bx + bw] = mat
    return vox


def make_scene_buffers(scene_kind: str, proj: np.ndarray):
    """Create 1920x1080 depthtex1 (f4) and colortex1 (u2x4) for a synthetic scene."""
    y_idx, x_idx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (x_idx + 0.5) / W
    v = (y_idx + 0.5) / H
    ndc_x = u * 2.0 - 1.0
    ndc_y = v * 2.0 - 1.0

    # Camera looking along -Z, slightly pitched down (eye at y=4 above ground)
    # Ray direction in view space (view == scene for identity modelview):
    tan_y = 1.0 / proj[1, 1]
    tan_x = 1.0 / proj[0, 0]
    dir_x = ndc_x * tan_x
    dir_y = ndc_y * tan_y
    dir_z = -np.ones_like(dir_x)
    inv_l = 1.0 / np.sqrt(dir_x * dir_x + dir_y * dir_y + dir_z * dir_z)
    rx, ry, rz = dir_x * inv_l, dir_y * inv_l, dir_z * inv_l

    near, far = 0.05, 512.0
    view_z = np.full((H, W), -512.0, dtype=np.float32)
    nx = np.zeros((H, W), dtype=np.float32)
    ny = np.ones((H, W), dtype=np.float32)
    nz = np.zeros((H, W), dtype=np.float32)
    alb_r = np.full((H, W), 0.72, dtype=np.float32)
    alb_g = np.full((H, W), 0.68, dtype=np.float32)
    alb_b = np.full((H, W), 0.62, dtype=np.float32)
    mask = np.zeros((H, W), dtype=np.float32)

    if scene_kind == "plaza_far":
        # Receding glossy floor (eye 5.5m above floor -> spans 5m..130m across lower half)
        hit = ry < -0.042
        t = np.where(hit, -5.5 / np.minimum(ry, -1e-4), 512.0)
        vz = np.where(hit, rz * t, -512.0)
        view_z = np.where((t < 130.0) & hit, vz, -512.0)
        is_floor = (t < 130.0) & hit
        # Mix polished stone (146), gold (12), concrete (149), wood (29) tiles
        tile_id = (((x_idx // 64).astype(np.int32) + (y_idx // 64).astype(np.int32)) & 3)
        m_tile = np.select(
            [tile_id == 0, tile_id == 1, tile_id == 2, tile_id == 3],
            [146.0, 12.0, 149.0, 29.0],
        )
        mask = np.where(is_floor, m_tile, 0.0)
        alb_r = np.where(tile_id == 1, 0.96, 0.62)
        alb_g = np.where(tile_id == 1, 0.76, 0.60)
        alb_b = np.where(tile_id == 1, 0.16, 0.56)
    elif scene_kind == "interior_mid":
        # Enclosed glossy hall: floor + vertical walls at 18m (0..35m view_dist)
        hit_floor = ry < -0.10
        t_floor = np.where(hit_floor, -3.5 / np.minimum(ry, -1e-4), 999.0)
        t_wall = -18.0 / np.minimum(rz, -1e-4)
        use_floor = t_floor < t_wall
        t = np.where(use_floor, t_floor, t_wall)
        view_z = rz * t
        ny = np.where(use_floor, 1.0, 0.0)
        nz = np.where(use_floor, 0.0, 1.0)
        tile_id = (((x_idx // 96).astype(np.int32) + (y_idx // 96).astype(np.int32)) & 3)
        mask = np.select(
            [tile_id == 0, tile_id == 1, tile_id == 2, tile_id == 3],
            [12.0, 146.0, 148.0, 29.0],
        )
        alb_r = np.where(tile_id == 0, 0.94, 0.58)
        alb_g = np.where(tile_id == 0, 0.74, 0.55)
        alb_b = np.where(tile_id == 0, 0.18, 0.50)
    else:  # sky_mirror_worst
        # Smooth ice/mirror floor stretching 6..105m reflecting mostly open sky
        hit = ry < -0.05
        t = np.where(hit, -6.0 / np.minimum(ry, -1e-4), 512.0)
        is_floor = hit & (t < 110.0)
        view_z = np.where(is_floor, rz * t, -512.0)
        mask = np.where(is_floor, 12.0, 0.0)
        alb_r[:] = 0.98
        alb_g[:] = 0.80
        alb_b[:] = 0.20

    # Convert linear view_z (< 0) to OpenGL non-linear depth in [0, 1]
    clip_z = proj[2, 2] * view_z + proj[2, 3]
    clip_w = -view_z
    ndc_z = clip_z / np.maximum(clip_w, 1e-4)
    depth = np.where(view_z <= -500.0, 1.0, np.clip(ndc_z * 0.5 + 0.5, 0.0, 0.999999)).astype(np.float32)

    oct_x, oct_y = encode_oct(nx, ny, nz)
    gbuf0 = np.zeros((H, W, 4), dtype=np.float32)
    gbuf0[:, :, 0] = pack_unorm_2x8(alb_r, alb_g)
    gbuf0[:, :, 1] = pack_unorm_2x8(alb_b, mask / 255.0)
    gbuf0[:, :, 2] = pack_unorm_2x8(oct_x, oct_y)
    gbuf0[:, :, 3] = pack_unorm_2x8(np.zeros((H, W), dtype=np.float32), np.ones((H, W), dtype=np.float32))
    return depth, gbuf0.astype(np.float32)


def compile_pt_refl(ctx: gl.Context, view_dist: float, ray_dist: float):
    os.environ["NO_INJECT"] = "shadowtex0"
    src = check.build("/world0/deferred4_a.csh", "comp", defs=(), vulkan=False)
    patched, count = re.subn(
        r"const\s+float\s+pt_refl_max_distance\s*=[^;]+;",
        f"const float pt_refl_max_distance = {view_dist:.1f};",
        src,
        count=1,
    )
    if count != 1:
        raise RuntimeError(f"Failed to patch pt_refl_max_distance (count={count})")
    if ray_dist != view_dist:
        patched, rcnt = re.subn(
            r"const\s+float\s+pt_refl_ray_distance\s*=[^;]+;",
            f"const float pt_refl_ray_distance = {ray_dist:.1f};",
            patched,
            count=1,
        )
        if rcnt != 1:
            raise RuntimeError(f"Failed to patch pt_refl_ray_distance (count={rcnt})")
    else:
        patched = re.sub(
            r"const\s+float\s+pt_refl_ray_distance\s*=[^;]+;",
            f"const float pt_refl_ray_distance = {ray_dist:.1f};",
            patched,
            count=1,
        )
    return ctx.compute_shader(patched)


def bind_uniforms(prog, proj, proj_inv, eye_mat, smv, sproj):
    def set_u(name, val):
        if name not in prog:
            return
        if isinstance(val, np.ndarray):
            prog[name].write(val.T.astype(np.float32).tobytes())
        else:
            prog[name].value = val

    set_u("gbufferModelView", eye_mat)
    set_u("gbufferModelViewInverse", eye_mat)
    set_u("gbufferProjection", proj)
    set_u("gbufferProjectionInverse", proj_inv)
    set_u("shadowModelView", smv)
    set_u("shadowProjection", sproj)
    set_u("cameraPosition", (128.0, 64.0, 128.0))
    set_u("cameraPositionInt", (128, 64, 128))
    set_u("cameraPositionFract", (0.0, 0.0, 0.0))
    set_u("near", 0.05)
    set_u("far", 512.0)
    set_u("eyeAltitude", 64.0)
    set_u("frameTimeCounter", 10.0)
    set_u("rainStrength", 0.0)
    set_u("wetness", 0.0)
    set_u("biome_may_rain", 0.0)
    set_u("eye_skylight", 1.0)
    set_u("isEyeInWater", 0)
    set_u("moonPhase", 0)
    set_u("taa_offset", (0.0, 0.0))
    set_u("light_dir", (0.4, 0.8, 0.44))


def time_program(ctx, prog, warmup=60, batch=40, repeats=3):
    gx = (W + 7) // 8
    gy = (H + 3) // 4
    for i in range(warmup):
        if "frameCounter" in prog:
            prog["frameCounter"].value = i
        prog.run(group_x=gx, group_y=gy, group_z=1)
        ctx.memory_barrier()
    ctx.finish()

    times_ms = []
    for r in range(repeats):
        q = ctx.query(time=True)
        with q:
            for i in range(batch):
                if "frameCounter" in prog:
                    prog["frameCounter"].value = warmup + r * batch + i
                prog.run(group_x=gx, group_y=gy, group_z=1)
                ctx.memory_barrier()
        ctx.finish()
        times_ms.append((q.elapsed / 1e6) / batch)
    return median(times_ms), min(times_ms), max(times_ms)


def main():
    os.environ["PHOTON_GPU"] = "1"
    ctx = gl.create_standalone_context(backend="egl", require=430)
    print(f"Offline GPU: {ctx.info['GL_RENDERER']}  ({W}x{H}, Wave32 8x4 -> {(W+7)//8}x{(H+3)//4} WGs)")

    proj = build_perspective()
    proj_inv = np.linalg.inv(proj).astype(np.float32)
    eye_mat = np.eye(4, dtype=np.float32)
    sproj = np.diag([1.0 / 128.0, 1.0 / 128.0, -1.0 / 256.0, 1.0]).astype(np.float32)

    # Shared textures & SSBOs
    vox_data = build_voxel_world()
    t_vox = ctx.texture3d((VOX_XZ, VOX_Y, VOX_XZ), 1, vox_data.tobytes(), dtype="u4")
    t_vox.filter = gl.NEAREST, gl.NEAREST
    t_shape = ctx.texture3d((VOX_XZ, VOX_Y, VOX_XZ), 1, np.zeros_like(vox_data).tobytes(), dtype="u4")
    t_shape.filter = gl.NEAREST, gl.NEAREST

    t_noise = ctx.texture((64, 64), 4, np.full((64, 64, 4), 128, dtype=np.uint8).tobytes(), dtype="f1")
    t_atlas = ctx.texture((256, 256), 4, np.full((256, 256, 4), 200, dtype=np.uint8).tobytes(), dtype="f1")
    t_c2 = ctx.texture((W, H), 4, dtype="f2")
    c4_data = np.full((108, 192, 4), 0.5, dtype=np.float16)
    t_c4 = ctx.texture((192, 108), 4, c4_data.tobytes(), dtype="f2")
    t_c8 = ctx.texture((64, 64), 4, np.full((64, 64, 4), 255, dtype=np.uint8).tobytes(), dtype="f1")
    t_shadow = ctx.depth_texture((512, 512))
    t_shadow.compare_func = "<="
    t_s0 = ctx.texture((64, 64), 1, np.ones((64, 64), dtype=np.float32).tobytes(), dtype="f4")
    t_sc0 = ctx.texture((64, 64), 4, np.full((64, 64, 4), 255, dtype=np.uint8).tobytes(), dtype="f1")

    # SSBOs: binding 1 (WorldCache), 4 (emitter index), 7 (face cache), 8 (pt_refl_buf)
    ssbo_wc = ctx.buffer(reserve=65536 * 32)
    ssbo_wc.clear()
    ssbo_wc.bind_to_storage_buffer(1)
    ssbo_em = ctx.buffer(reserve=65536 * 16)
    ssbo_em.clear()
    ssbo_em.bind_to_storage_buffer(4)
    ssbo_fc = ctx.buffer(reserve=262144 * 32)
    ssbo_fc.clear()
    ssbo_fc.bind_to_storage_buffer(7)
    ssbo_pt = ctx.buffer(reserve=W * H * 3 * 16)
    ssbo_pt.clear()
    ssbo_pt.bind_to_storage_buffer(8)

    prog_56 = compile_pt_refl(ctx, 56.0, 56.0)
    prog_96_64 = compile_pt_refl(ctx, 96.0, 64.0)
    prog_96 = compile_pt_refl(ctx, 96.0, 96.0)

    def bind_textures(prog, t_depth, t_c1):
        tex_map = [
            ("noisetex", t_noise),
            ("block_atlas", t_atlas),
            ("colortex1", t_c1),
            ("colortex2", t_c2),
            ("colortex4", t_c4),
            ("colortex8", t_c8),
            ("depthtex1", t_depth),
            ("shadowtex1", t_shadow),
            ("shadowtex0", t_s0),
            ("shadowcolor0", t_sc0),
            ("voxel_sampler", t_vox),
            ("voxel_shape_sampler", t_shape),
        ]
        for unit, (name, tex) in enumerate(tex_map):
            if name in prog:
                tex.use(unit)
                prog[name].value = unit

    print(
        f"\n{'Scene':17s} | {'Traced%(56->96)':>15s} | {'56/56 A1':>9s} | "
        f"{'96v/64r':>9s} | {'96/96':>9s} | {'56/56 A2':>9s} | "
        f"{'Δ(96v/64r)':>15s} | {'Δ(96/96)':>15s} | {'Clock'}"
    )
    print("-" * 124)
    for scene in ("plaza_far", "interior_mid", "sky_mirror_worst"):
        depth_np, c1_np = make_scene_buffers(scene, proj)
        t_depth = ctx.texture((W, H), 1, depth_np.tobytes(), dtype="f4")
        t_depth.filter = gl.NEAREST, gl.NEAREST
        t_c1 = ctx.texture((W, H), 4, c1_np.tobytes(), dtype="f4")
        t_c1.filter = gl.NEAREST, gl.NEAREST

        for p in (prog_56, prog_96_64, prog_96):
            bind_uniforms(p, proj, proj_inv, eye_mat, eye_mat, sproj)
            bind_textures(p, t_depth, t_c1)

        def read_traced_pct():
            raw = np.frombuffer(ssbo_pt.read(W * H * 16), dtype=np.uint32).reshape(W * H, 4)
            hd = np.frombuffer(raw[:, 1].tobytes(), dtype=np.float16).reshape(W * H, 2)[:, 1]
            return float(np.mean(hd > 0.0) * 100.0)

        # Warm GPU clocks to steady boost before A-B-C-A (no mid-run readbacks!)
        time_program(ctx, prog_56, warmup=120, batch=40, repeats=1)
        a1, _, _ = time_program(ctx, prog_56, warmup=30, batch=40, repeats=3)
        b64, _, _ = time_program(ctx, prog_96_64, warmup=30, batch=40, repeats=3)
        b96, _, _ = time_program(ctx, prog_96, warmup=30, batch=40, repeats=3)
        a2, _, _ = time_program(ctx, prog_56, warmup=30, batch=40, repeats=3)
        pw, sclk = gpu_telemetry()
        time_program(ctx, prog_56, warmup=0, batch=1, repeats=1)
        tr_56 = read_traced_pct()
        time_program(ctx, prog_96, warmup=0, batch=1, repeats=1)
        tr_96 = read_traced_pct()
        base = 0.5 * (a1 + a2)
        d64 = b64 - base
        d96 = b96 - base
        print(
            f"{scene:17s} | {tr_56:5.1f}% -> {tr_96:5.1f}% | {a1:6.3f} ms | "
            f"{b64:6.3f} ms | {b96:6.3f} ms | {a2:6.3f} ms | "
            f"{d64:+6.3f} ({d64/base*100:+4.1f}%) | {d96:+6.3f} ({d96/base*100:+4.1f}%) | {pw}W {sclk}"
        )

        t_depth.release()
        t_c1.release()


if __name__ == "__main__":
    main()
