#!/usr/bin/env python3
"""Unified GPU benchmark, feature ablation, 3D geometry audit, and render tool for Photon clouds.

Usage (with PHOTON_GPU=1 and offline venv python):
  python3 tools/cloud_eval/bench.py gpu [--scenes Day10_Sunset,Day16_Storm]
  python3 tools/cloud_eval/bench.py ablate [--scene Day10_Sunset_Hz]
  python3 tools/cloud_eval/bench.py audit [--scene Day16_Storm] [--slice]
  python3 tools/cloud_eval/bench.py render cb_showcase --out tools/cloud_eval/les/scratch/out.png
"""

import argparse
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "offline"))
os.environ.setdefault("SHADER_ROOT", str(ROOT / "shaders"))
os.environ.setdefault("NO_INJECT", "shadowtex0")

from runtime import Renderer, SHADERS, check, write_png
from clouds import (
    Suite,
    source,
    set_camera,
    set_weather,
    _scene_camera_uniforms,
    _scene_weather_uniforms,
    _set_program_uniforms,
)

SCENES = {
    "Day10_Cumulus":    {"time": 244800, "weather": "clear",   "camera": [0, 96, 0, 115, -14], "fov": 88, "exposure": 0.18},
    "Day10_Sunset":     {"time": 252250, "weather": "clear",   "camera": [0, 96, 0,  90, -14], "fov": 88, "exposure": 0.28},
    "Day10_Sunset_Hz":  {"time": 252250, "weather": "clear",   "camera": [0, 96, 0,  90,  -6], "fov": 90, "exposure": 0.28},
    "Day10_Sunset_Low": {"time": 252650, "weather": "clear",   "camera": [0, 96, 0,  90,  -8], "fov": 90, "exposure": 0.34},
    "Day10_Sunset_Aw":  {"time": 252250, "weather": "clear",   "camera": [0, 96, 0, -90, -14], "fov": 88, "exposure": 0.28},
    "Day10_Sunset_Sd":  {"time": 252250, "weather": "clear",   "camera": [0, 96, 0,   0, -14], "fov": 88, "exposure": 0.28},
    "Day11_Clear":      {"time": 268800, "weather": "clear",   "camera": [0, 96, 0,  90, -14], "fov": 88, "exposure": 0.18},
    "Day15_Rain":       {"time": 364800, "weather": "rain",    "camera": [0, 96, 0, 100, -18], "fov": 88, "exposure": 0.22},
    "Day16_Storm":      {"time": 388800, "weather": "thunder", "camera": [0, 96, 0,  90, -14], "fov": 88, "exposure": 0.22},
    "Day16_StormSun":   {"time": 396250, "weather": "thunder", "camera": [0, 96, 0,  90, -10], "fov": 88, "exposure": 0.30},
    "Day20_MultiZ":     {"time": 484800, "weather": "clear",   "camera": [0, 96, 0, 115, -14], "fov": 88, "exposure": 0.18},
    "Day20_MultiZ_Sun": {"time": 492250, "weather": "clear",   "camera": [0, 96, 0,  90, -10], "fov": 88, "exposure": 0.28},
    "Day20_MultiZ_Hz":  {"time": 492550, "weather": "clear",   "camera": [0, 96, 0,  90,  -6], "fov": 90, "exposure": 0.34},
    "Day24_Night":      {"time": 594000, "weather": "clear",   "camera": [0, 96, 0, 180, -18], "fov": 88, "exposure": 6.00},
    # Expanded meteorological cloud catalog anchors (Day 21..30)
    "Day21_Cirrostratus":  {"time": 508800, "weather": "clear",   "camera": [0, 96, 0,  90, -26], "fov": 88, "exposure": 0.18},
    "Day22_Altocumulus":   {"time": 532800, "weather": "clear",   "camera": [0, 96, 0, 100, -64], "fov": 86, "exposure": 0.18},
    "Day23_Altostratus":   {"time": 556800, "weather": "clear",   "camera": [0, 96, 0,  90, -20], "fov": 88, "exposure": 0.20},
    "Day24_Fractocumulus": {"time": 580800, "weather": "clear",   "camera": [0, 96, 0, 115, -16], "fov": 88, "exposure": 0.18},
    "Day25_Stratus":       {"time": 604800, "weather": "clear",   "camera": [0, 96, 0, 100, -18], "fov": 88, "exposure": 0.22},
    "Day26_Asperitas":     {"time": 636250, "weather": "clear",   "camera": [0, 96, 0,  90, -22], "fov": 90, "exposure": 0.34},
    "Day27_IsolatedCb":    {"time": 660250, "weather": "clear",   "camera": [0, 96, 0,  90, -14], "fov": 86, "exposure": 0.28},
    "Day28_Cumulonimbus":  {"time": 676800, "weather": "clear",   "camera": [0, 96, 0,  90, -14], "fov": 86, "exposure": 0.20},
    "Day29_Showers":       {"time": 700800, "weather": "rain",    "camera": [0, 96, 0,  95, -16], "fov": 88, "exposure": 0.22},
    "Day30_Supercell":     {"time": 724800, "weather": "thunder", "camera": [0, 96, 0,  90, -14], "fov": 86, "exposure": 0.24},
}

DEFAULT_GPU_SCENES = [
    "Day10_Cumulus", "Day10_Sunset", "Day10_Sunset_Hz",
    "Day11_Clear", "Day15_Rain", "Day16_Storm", "Day16_StormSun",
    "Day20_MultiZ", "Day20_MultiZ_Sun",
]


def read_power():
    for hw in Path("/sys/class/drm/card1/device/hwmon").glob("hwmon*/power1_average"):
        try:
            return f"{int(hw.read_text().strip()) / 1e6:.0f}W"
        except Exception:
            pass
    return "n/a"


def _vertex_preamble(defines, keep_setup=False):
    vertex = check.build("/world0/deferred1.vsh", "comp", ["CLOUDS_DEBUG_DAY_ANCHORS"] + list(defines or []))
    if keep_setup:
        vertex, _, _ = vertex.partition("vec2 vertex_pos = gl_Vertex")
        vertex = vertex.replace("void main() {\n    uv = gl_MultiTexCoord0.xy;", "void setup_clouds() {") + "\n}\n"
    else:
        vertex, _, _ = vertex.partition("void main()")
    vertex = vertex.replace("out vec2 uv;", "").replace("flat out ", "")
    return re.sub(r"^#extension[^\n]*", "", vertex, flags=re.M)


def _camera_src():
    cam = check.resolve(SHADERS / "include/utility/camera_motion.glsl")
    return re.sub(r"uniform vec3 (previousCameraPosition|cameraPosition);", "", cam)


SETUP_SSBO_DECL = """
layout(std430, binding = 6) {qual} buffer CloudSetupBuf {{
    vec4 s_sun; vec4 s_moon; vec4 s_sky; vec4 s_cloud_sky_zen; vec4 s_cloud_sky_fwd; vec4 s_cloud_sky_back;
    vec4 p_geom; vec4 p_low; vec4 p_conv; vec4 p_org; vec4 p_opt; vec4 p_high;
}};
"""

SHARED_TEX_DECL = """
uniform sampler3D shape_vol;
uniform sampler3D detail_vol;
uniform sampler2D cloud_profile_lut;
#define SAMPLER_CLOUD_SHAPE shape_vol
#define SAMPLER_CLOUD_DETAIL detail_vol
uniform sampler3D cloud_light_a_sampler;
#ifndef BENCH_NO_LIGHT_VOLUME
#define CLOUD_HAS_LIGHT_VOLUME
#endif
#define CLOUD_HAS_SKY_RADIANCE
#ifdef CLOUDS_VOLUMETRIC_PRECOMPUTE_LOCAL_COVERAGE
#define CLOUDS_USE_LOCAL_COVERAGE_MAP
#endif
"""


def make_setup_src():
    return "\n".join([
        _vertex_preamble([], keep_setup=True),
        _camera_src(),
        "layout(local_size_x = 1) in;",
        SETUP_SSBO_DECL.format(qual="writeonly"),
        """
        void main() {
            setup_clouds();
            s_sun = vec4(sun_color, 0.0); s_moon = vec4(moon_color, 0.0);
            s_sky = vec4(sky_color, 0.0);
            s_cloud_sky_zen = vec4(cloud_sky_zenith, 0.0);
            s_cloud_sky_fwd = vec4(cloud_sky_fwd, 0.0);
            s_cloud_sky_back = vec4(cloud_sky_back, 0.0);
            p_geom = clouds_params.geometry; p_low = clouds_params.low_shape;
            p_conv = clouds_params.convection; p_org = clouds_params.organization;
            p_opt = clouds_params.optics; p_high = clouds_params.high_and_rays;
        }
        """,
    ])


def make_prep_cov_src():
    cov = check.resolve(SHADERS / "include/sky/clouds/coverage_map.glsl").replace("uniform float day_factor;", "")
    return "\n".join([
        _vertex_preamble([]),
        _camera_src(),
        cov,
        "layout(local_size_x = 8, local_size_y = 4) in;",
        "layout(std430, binding = 0) writeonly buffer Out { vec4 out_px[]; };",
        SETUP_SSBO_DECL.format(qual="readonly"),
        """
        void main() {
            ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
            if (any(greaterThanEqual(xy, ivec2(512)))) return;
            clouds_params = CloudsParameters(p_geom, p_low, p_conv, p_org, p_opt, p_high);
            vec2 uv = (vec2(xy) + 0.5) / 512.0;
            out_px[xy.y * 512 + xy.x] = vec4(1.0, 0.0, render_clouds_coverage_map(uv));
        }
        """,
    ])


def make_prep_shadow_src():
    shadows = check.resolve(SHADERS / "include/lighting/cloud_shadows.glsl").replace("uniform float day_factor;", "")
    return "\n".join([
        _vertex_preamble(["PROGRAM_PREPARE1"]),
        _camera_src(),
        SHARED_TEX_DECL,
        shadows,
        "layout(local_size_x = 8, local_size_y = 4) in;",
        "layout(std430, binding = 0) writeonly buffer Out { vec4 out_px[]; };",
        SETUP_SSBO_DECL.format(qual="readonly"),
        """
        void main() {
            ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
            if (any(greaterThanEqual(xy, ivec2(512)))) return;
            clouds_params = CloudsParameters(p_geom, p_low, p_conv, p_org, p_opt, p_high);
            vec2 uv = (vec2(xy) + 0.5) / 512.0;
            out_px[xy.y * 512 + xy.x] = vec4(render_cloud_shadow_map(uv), texelFetch(colortex8, xy, 0).zw);
        }
        """,
    ])


def make_d1_w32_src(defines=None, patch_fn=None):
    eff = list(defines or [])
    clouds = check.resolve(SHADERS / "include/sky/clouds.glsl").replace("uniform float day_factor;", "")
    if patch_fn is not None:
        clouds = patch_fn(clouds)
    return "\n".join([
        _vertex_preamble(eff),
        _camera_src(),
        check.resolve(SHADERS / "include/utility/random.glsl"),
        SHARED_TEX_DECL,
        clouds,
        "layout(local_size_x = 8, local_size_y = 4) in;",
        "layout(std430, binding = 0) writeonly buffer Out { vec4 out_px[]; };",
        SETUP_SSBO_DECL.format(qual="readonly"),
        """
        uniform ivec2 resolution;
        uniform float half_width;
        uniform vec3 forward, right, up;
        uniform sampler2D cloud_seeds;
        void main() {
            ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
            if (any(greaterThanEqual(xy, resolution))) return;
            sun_color = s_sun.rgb; moon_color = s_moon.rgb;
            sky_color = s_sky.rgb;
            cloud_sky_zenith = s_cloud_sky_zen.rgb;
            cloud_sky_fwd = s_cloud_sky_fwd.rgb;
            cloud_sky_back = s_cloud_sky_back.rgb;
            clouds_params = CloudsParameters(p_geom, p_low, p_conv, p_org, p_opt, p_high);
            vec2 pos = (2.0 * vec2(xy) + 1.0 - vec2(resolution)) * (half_width / float(resolution.x));
            vec3 dir = normalize(forward + pos.x * right - pos.y * up);
            vec3 eye = vec3(0.0, planet_radius + CLOUDS_SCALE * (eyeAltitude - SEA_LEVEL), 0.0);
            vec3 seed = texelFetch(cloud_seeds, cloud_seed_texel(xy), 0).rgb;
            CloudsResult c = draw_clouds(eye, dir, vec3(0.0), -1.0, r1(0, seed.r), r2(0, seed.gb));
            out_px[xy.y * resolution.x + xy.x] = vec4(c.scattering.rgb, c.transmittance);
        }
        """,
    ])


def bind_tex(r, prog):
    for idx, name in enumerate(r.textures):
        r.textures[name].use(idx)
        if name in prog:
            prog[name].value = idx


def bench_ms(r, fn, warm=15, n=13):
    for _ in range(warm):
        fn()
    r.ctx.finish()
    ts = []
    for _ in range(n):
        q = r.ctx.query(time=True)
        with q:
            fn()
        r.ctx.finish()
        ts.append(q.elapsed / 1e6)
    ts.sort()
    return ts[len(ts) // 2]


def cmd_gpu(args):
    names = args.scenes.split(",") if args.scenes else DEFAULT_GPU_SCENES
    r = Renderer(source([], mode="realtime"))
    suite = Suite(r, defines=[], use_scatter=True)
    p_setup = r.ctx.compute_shader(make_setup_src())
    p_cov = r.ctx.compute_shader(make_prep_cov_src())
    p_shd = r.ctx.compute_shader(make_prep_shadow_src())
    p_d0 = r.ctx.compute_shader(make_d1_w32_src(["PROGRAM_DEFERRED0"]))
    p_d1 = r.ctx.compute_shader(make_d1_w32_src([]))
    buf = r.ctx.buffer(reserve=960 * 540 * 16)
    setup_buf = r.ctx.buffer(reserve=256)

    # Boost clocks once
    sc0 = SCENES[names[0]]
    set_camera(r, sc0); set_weather(r, sc0)
    suite.bake(0); suite.bake_scatter(sc0, cold=True)
    buf.bind_to_storage_buffer(0); setup_buf.bind_to_storage_buffer(6)
    uni0 = {**_scene_camera_uniforms(sc0), **_scene_weather_uniforms(sc0)}
    bind_tex(r, p_setup); _set_program_uniforms(p_setup, uni0); p_setup.run(1, 1, 1); r.ctx.memory_barrier()
    bind_tex(r, p_d1); _set_program_uniforms(p_d1, {**uni0, "resolution": (960, 540)})
    for _ in range(50):
        p_d1.run(120, 135, 1); r.ctx.memory_barrier()
    r.ctx.finish()

    print(f"{'Scene':16s} | {'p0':>4s} | {'p1Sh':>4s} | {'d0':>4s} | {'scW':>4s} | {'d1_TU2':>6s} | {'d1_TU3':>6s} | {'GameTU2':>7s} | {'GameTU3':>7s} | TDP")
    print("-" * 98)
    for name in names:
        sc = SCENES[name]
        set_camera(r, sc); set_weather(r, sc)
        suite.bake(0); suite.bake_scatter(sc, cold=True)
        buf.bind_to_storage_buffer(0); setup_buf.bind_to_storage_buffer(6)
        uni = {**_scene_camera_uniforms(sc), **_scene_weather_uniforms(sc)}
        bind_tex(r, p_setup); _set_program_uniforms(p_setup, uni); p_setup.run(1, 1, 1); r.ctx.memory_barrier()

        bind_tex(r, p_cov); _set_program_uniforms(p_cov, uni)
        t_p0 = bench_ms(r, lambda: (p_cov.run(64, 128, 1), r.ctx.memory_barrier()), warm=8, n=9)

        bind_tex(r, p_shd); _set_program_uniforms(p_shd, uni)
        t_p1 = bench_ms(r, lambda: (p_shd.run(64, 128, 1), r.ctx.memory_barrier()), warm=10, n=11)

        bind_tex(r, p_d0); _set_program_uniforms(p_d0, {**uni, "resolution": (192, 108)})
        t_d0 = bench_ms(r, lambda: (p_d0.run(24, 27, 1), r.ctx.memory_barrier()), warm=10, n=11)

        t_sc = bench_ms(r, lambda: suite.bake_scatter(sc, cold=False), warm=8, n=9)

        buf.bind_to_storage_buffer(0); setup_buf.bind_to_storage_buffer(6)
        bind_tex(r, p_d1); _set_program_uniforms(p_d1, {**uni, "resolution": (960, 540)})
        t_tu2 = bench_ms(r, lambda: (p_d1.run(120, 135, 1), r.ctx.memory_barrier()), warm=15, n=13)

        _set_program_uniforms(p_d1, {**uni, "resolution": (640, 360)})
        t_tu3 = bench_ms(r, lambda: (p_d1.run(80, 90, 1), r.ctx.memory_barrier()), warm=15, n=13)

        g2 = t_p0 + t_p1 + t_d0 + t_sc + 0.55 * t_tu2
        g3 = t_p0 + t_p1 + t_d0 + t_sc + 0.55 * t_tu3
        print(f"{name:16s} | {t_p0:4.2f} | {t_p1:4.2f} | {t_d0:4.2f} | {t_sc:4.2f} | {t_tu2:6.2f} | {t_tu3:6.2f} | {g2:6.2f}m | {g3:6.2f}m | {read_power()}")


def cmd_ablate(args):
    sc = SCENES[args.scene]
    W, H = map(int, args.res.split("x"))
    gx, gy = (W + 7) // 8, (H + 3) // 4
    r = Renderer(source([], mode="realtime"))
    suite = Suite(r, defines=[], use_scatter=True)
    p_setup = r.ctx.compute_shader(make_setup_src())
    buf = r.ctx.buffer(reserve=W * H * 16)
    setup_buf = r.ctx.buffer(reserve=256)

    set_camera(r, sc); set_weather(r, sc)
    suite.bake(0); suite.bake_scatter(sc, cold=True)
    buf.bind_to_storage_buffer(0); setup_buf.bind_to_storage_buffer(6)
    uni = {**_scene_camera_uniforms(sc), **_scene_weather_uniforms(sc), "resolution": (W, H)}
    bind_tex(r, p_setup); _set_program_uniforms(p_setup, uni); p_setup.run(1, 1, 1); r.ctx.memory_barrier()

    variants = [
        ("BASELINE",         [], None),
        ("NO_SPATIAL_NDF",   [], lambda s: s.replace("if (spatial_mix <= 0.005) return base_hft;", "return base_hft;")),
        ("NO_CIRRUS",        ["!CLOUDS_CIRRUS"], None),
        ("NO_CUBIC3",        [], lambda s: s.replace("bool use_cubic = (detail_mode == 2) && ray_dist > 0.0 && ray_dist < 4500.0;", "bool use_cubic = false;")),
        ("NO_P25D",          [], lambda s: s.replace("if (detail_mode == 2 && ray_dist > 0.0 && ray_dist < 6000.0 && anvil_band < 0.25 && cb_tower_w < 0.25)", "if (false)")),
        ("NO_FRACTUS",       [], lambda s: s.replace("return hzd_fractus_density(", "return 0.0 * hzd_fractus_density(")),
        ("NO_NUBIS3",        [], lambda s: s.replace("if (detail_mode >= 1)", "if (false)")),
        ("NO_SUN_FAR_2D",    [], lambda s: s.replace("if (total_limit > near_limit + 200.0 && depth < max_depth)", "if (false)")),
        ("SUN_3_TAPS",       [], lambda s: s.replace("int count = coarse_sun ? min(base_count, 4) : base_count;", "int count = 3;")),
        ("NO_SUN_MARCH",     [], lambda s: s.replace("sun_tau = cloud_sun_depth(lit_pos, light, jitter, cam_dist, view_trans);", "sun_tau = 0.5;")),
        ("NO_LIGHT_VOL",     ["BENCH_NO_LIGHT_VOLUME"], None),
        ("NO_GROUND_9TAP",   ["!CLOUD_SHADOWS"], None),
        ("SKIN_42_GR124",    [], lambda s: s.replace("const float cloud_skin_step = 28.0;", "const float cloud_skin_step = 42.0;").replace("skin = min(skin * 1.18, coarse);", "skin = min(skin * 1.24, coarse);")),
        ("STEPS_20_10",      ["CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H=20", "CLOUDS_VOLUMETRIC_PRIMARY_STEPS_Z=10"], None),
        ("DIST_60KM",        ["CLOUDS_VOLUMETRIC_DISTANCE=60000.0"], None),
    ]

    print(f"=== d1_clouds Ablation on {args.scene} ({W}x{H}, Wave32) ===")
    base_ms = None
    for label, defs, pfn in variants:
        prog = r.ctx.compute_shader(make_d1_w32_src(defs, pfn))
        buf.bind_to_storage_buffer(0); setup_buf.bind_to_storage_buffer(6)
        bind_tex(r, prog); _set_program_uniforms(prog, uni)
        # Stronger warmup (45 dispatches) keeps RDNA2 boost clock steady (~210W) across variants
        ms = bench_ms(r, lambda: (prog.run(gx, gy, 1), r.ctx.memory_barrier()), warm=45, n=15)
        if base_ms is None:
            base_ms = ms
        delta = ms - base_ms
        pct = (delta / base_ms) * 100.0 if base_ms > 0 else 0.0
        print(f"  {label:18s}: {ms:5.2f} ms  ({delta:+5.2f} ms, {pct:+5.1f}%)  TDP={read_power()}")
        prog.release()


def cmd_audit(args):
    sc = SCENES[args.scene]
    r = Renderer(source([], mode="realtime"))
    suite = Suite(r, defines=[], use_scatter=False)
    print("Suite.verify():", suite.verify())
    set_camera(r, sc); set_weather(r, sc)
    suite.bake(0)
    g = r.dispatch(64 * 64, stage_id=6, grid_size=64, grid_extent_m=60000.0)
    z_top, tau = g[:, 1], g[:, 2]
    occ = z_top > 0.0
    hi = z_top > 0.65
    print(f"{args.scene} 60x60km 3D audit:")
    print(f"  occupied={occ.mean()*100:.1f}%  upper(>0.65)={hi.mean()*100:.1f}%  clip(>=0.99)={(z_top>=0.99).mean()*100:.2f}%  NaN={int((~np.isfinite(g)).sum())}")
    if occ.any():
        print(f"  tau p10/p50/p90/p99 = {np.percentile(tau[occ], [10, 50, 90, 99]).round(1)}")


def find_nearest_cb(time_ticks, max_r=0.72):
    def cf_hash_u(px, py, salt):
        h = ((px & 0xffffffff) * 374761393 + (py & 0xffffffff) * 668265263 + (salt & 0xffffffff) * 2246822519) & 0xffffffff
        h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff
        return (h ^ (h >> 16)) & 0xffffffff
    day, ticks = divmod(time_ticks, 24000)
    world_age = ((day % 128) * 24000 + ticks) / 20.0
    ang = math.radians(30.0)
    wd = (math.cos(ang), math.sin(ang))
    adv0 = (-0.5 * wd[0] * 25.0 * world_age, -0.5 * wd[1] * 25.0 * world_age)
    PITCH = 68000.0
    c29, s29 = 0.8746197, 0.4848096
    gpx = (c29 * adv0[0] + s29 * adv0[1]) / PITCH
    gpy = (-s29 * adv0[0] + c29 * adv0[1]) / PITCH
    bx, by = math.floor(gpx), math.floor(gpy)
    best = None
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            cx, cy = bx + dx, by + dy
            h0 = cf_hash_u(cx, cy, 8231)
            r_sp = (h0 & 65535) / 65535.0
            if r_sp < max_r:
                h1 = cf_hash_u(cx, cy, 8243)
                jx = 0.25 + 0.50 * ((h1 & 65535) / 65535.0)
                jy = 0.25 + 0.50 * ((h1 >> 16) / 65535.0)
                drx = (cx + jx - gpx) * PITCH
                dry = (cy + jy - gpy) * PITCH
                wx = c29 * drx - s29 * dry
                wz = s29 * drx + c29 * dry
                d = math.hypot(wx, wz)
                if best is None or d < best[0]:
                    best = (d, wx, wz, r_sp)
    return best


def yaw_toward(cam_x, cam_z, tgt_x, tgt_z):
    return math.degrees(math.atan2(tgt_z - cam_z, tgt_x - cam_x)) - 90.0


def cmd_render(args):
    W, H = map(int, args.size.split("x"))
    r = Renderer(source([], mode="realtime"))
    suite = Suite(r, defines=[], use_scatter=True)

    def render_one(sc, label):
        for idx, tname in enumerate(r.textures):
            r.textures[tname].use(idx)
        set_camera(r, sc); set_weather(r, sc)
        suite.bake(0); suite.bake_scatter(sc, cold=True)
        for idx, tname in enumerate(r.textures):
            r.textures[tname].use(idx)
        set_camera(r, sc); set_weather(r, sc)
        data = r.dispatch(W * H, stage_id=3, samples=args.spp, resolution=(W, H), exposure=sc["exposure"])
        nans = int((~np.isfinite(data)).sum())
        rgb = np.clip(data[:, :3].reshape(H, W, 3) * 255.0, 0, 255).astype(np.uint8)
        print(f"  {label}: NaN={nans}")
        return rgb

    if args.preset == "sunset_360":
        specs = [
            (SCENES["Day10_Sunset"],    "1. Day10 Sunset Facing"),
            (SCENES["Day10_Sunset_Hz"], "2. Day10 Sunset Horizon"),
            (SCENES["Day10_Sunset_Sd"], "3. Day10 Sunset Side"),
            (SCENES["Day10_Sunset_Aw"], "4. Day10 Sunset Away"),
        ]
    elif args.preset == "cb_showcase":
        set_camera(r, SCENES["Day16_Storm"]); set_weather(r, SCENES["Day16_Storm"])
        base_y = float(r.dispatch(1, stage_id=8)[0][0])
        _, cx_d, cz_d, _ = find_nearest_cb(388800)
        _, cx_s, cz_s, _ = find_nearest_cb(396250)
        wdx, wdz = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        sdx, sdz = wdz, -wdx
        tx_d, tz_d = cx_d + 2800 * wdx, cz_d + 2800 * wdz
        tx_s, tz_s = cx_s + 2800 * wdx, cz_s + 2800 * wdz
        specs = [
            ({"time": 388800, "weather": "thunder", "camera": [tx_d - 16000 * sdx, base_y + 2800, tz_d - 16000 * sdz, yaw_toward(tx_d - 16000 * sdx, tz_d - 16000 * sdz, tx_d, tz_d), -3.0], "fov": 82, "exposure": 0.20}, "1. Cb Mid-Alt Flythrough"),
            ({"time": 388800, "weather": "thunder", "camera": [tx_d - 19000 * sdx, 96.0,          tz_d - 19000 * sdz, yaw_toward(tx_d - 19000 * sdx, tz_d - 19000 * sdz, tx_d, tz_d), -16.0], "fov": 86, "exposure": 0.22}, "2. Cb Ground View"),
            ({"time": 396250, "weather": "thunder", "camera": [tx_s - 18000 * sdx, base_y + 2200, tz_s - 18000 * sdz, yaw_toward(tx_s - 18000 * sdx, tz_s - 18000 * sdz, tx_s, tz_s), -5.0], "fov": 82, "exposure": 0.30}, "3. Cb Sunset Side"),
            ({"time": 388800, "weather": "thunder", "camera": [tx_d - 22000 * sdx, base_y + 5800, tz_d - 22000 * sdz, yaw_toward(tx_d - 22000 * sdx, tz_d - 22000 * sdz, tx_d, tz_d), +10.0], "fov": 84, "exposure": 0.18}, "4. Cb Above Deck Aerial"),
        ]
    elif args.preset == "catalog_high":
        specs = [
            (SCENES["Day21_Cirrostratus"], "1. Day21 Cirrostratus (22-deg Halo)"),
            (SCENES["Day22_Altocumulus"],  "2. Day22 Altocumulus Zenith (B4)"),
            ({"time": 532800, "weather": "clear", "camera": [0, 96, 0, 130, -48], "fov": 86, "exposure": 0.18}, "3. Day22 Altocumulus Mid-Sky (B4)"),
            (SCENES["Day23_Altostratus"],  "4. Day23 Altostratus"),
        ]
    elif args.preset == "catalog_dry":
        specs = [
            (SCENES["Day24_Fractocumulus"], "1. Day24 Fractocumulus"),
            (SCENES["Day25_Stratus"],       "2. Day25 Stratus (C3 Ground)"),
            ({"time": 604800, "weather": "clear", "camera": [0, 2900, 0, 100, +10], "fov": 88, "exposure": 0.18}, "3. Day25 Stratus Sea of Clouds (C3 Above)"),
            (SCENES["Day26_Asperitas"],     "4. Day26 Asperitas (Sunset)"),
        ]
    elif args.preset == "catalog_front":
        wdx, wdz = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        sdx, sdz = wdz, -wdx
        _, cx27, cz27, _ = find_nearest_cb(660250, max_r=0.58)
        _, cx28, cz28, _ = find_nearest_cb(676800, max_r=0.34)
        tx27, tz27 = cx27 + 4500 * wdx, cz27 + 4500 * wdz
        # Aim directly at center of the 2x-wider colossal D2 cloud massif from ~36 km side view!
        tx28, tz28 = cx28 + 10500 * wdx, cz28 + 10500 * wdz
        cam27_x, cam27_z = tx27 - 30000 * sdx, tz27 - 30000 * sdz
        cam28_x, cam28_z = tx28 - 38000 * sdx, tz28 - 38000 * sdz
        cam28_x2, cam28_z2 = tx28 + 38000 * sdx, tz28 + 38000 * sdz
        specs = [
            ({"time": 660250, "weather": "clear", "camera": [cam27_x, 96.0, cam27_z, yaw_toward(cam27_x, cam27_z, tx27, tz27), -12.0], "fov": 86, "exposure": 0.28}, "1. Day27 Isolated Cb Anvil 2x (D1 Sunset)"),
            ({"time": 676800, "weather": "clear", "camera": [cam28_x, 96.0, cam28_z, yaw_toward(cam28_x, cam28_z, tx28, tz28), -11.0], "fov": 90, "exposure": 0.20}, "2. Day28 Massive Cb 2x (D2 Side A)"),
            ({"time": 676800, "weather": "clear", "camera": [cam28_x2, 96.0, cam28_z2, yaw_toward(cam28_x2, cam28_z2, tx28, tz28), -11.0], "fov": 90, "exposure": 0.20}, "3. Day28 Massive Cb 2x (D2 Side B)"),
            (SCENES["Day29_Showers"], "4. Day29 Convective Showers (E4)"),
        ]
    elif args.preset == "catalog_storm":
        wdx, wdz = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        sdx, sdz = wdz, -wdx
        _, cx30, cz30, _ = find_nearest_cb(724800, max_r=0.40)
        _, cx30s, cz30s, _ = find_nearest_cb(732200, max_r=0.40)
        tx30, tz30 = cx30 + 2000 * wdx, cz30 + 2000 * wdz
        tx30s, tz30s = cx30s + 2000 * wdx, cz30s + 2000 * wdz
        cam30_x, cam30_z = tx30 - 30000 * sdx, tz30 - 30000 * sdz
        cam30s_x, cam30s_z = tx30s - 30000 * sdx, tz30s - 30000 * sdz
        specs = [
            ({"time": 724800, "weather": "thunder", "camera": [cam30_x, 96.0, cam30_z, yaw_toward(cam30_x, cam30_z, tx30, tz30), -11.0], "fov": 88, "exposure": 0.24}, "1. Day30 Supercell 2x Day 30km (D5)"),
            ({"time": 732200, "weather": "thunder", "camera": [cam30s_x, 96.0, cam30s_z, yaw_toward(cam30s_x, cam30s_z, tx30s, tz30s), -11.0], "fov": 88, "exposure": 0.34}, "2. Day30 Supercell 2x Sunset 30km (D5)"),
            ({"time": 724800, "weather": "thunder", "camera": [cx30, 96.0, cz30, yaw_toward(cx30, cz30, cx30 + wdx * 1000, cz30 + wdz * 1000), -26.0], "fov": 96, "exposure": 0.26}, "3. Day30 Directly Under Center (Downwind)"),
            ({"time": 732200, "weather": "thunder", "camera": [cx30s, 96.0, cz30s, yaw_toward(cx30s, cz30s, cx30s + sdx * 1000, cz30s + sdz * 1000), -26.0], "fov": 96, "exposure": 0.36}, "4. Day30 Directly Under Center (Side Sunset)"),
        ]
    else:
        raise ValueError(f"Unknown preset: {args.preset}")

    tiles = [render_one(sc, lbl) for sc, lbl in specs]
    grid = np.concatenate([
        np.concatenate([tiles[0], tiles[1]], axis=1),
        np.concatenate([tiles[2], tiles[3]], axis=1),
    ], axis=0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_png(out, grid)
    print(f"Saved {out} ({grid.shape[1]}x{grid.shape[0]})")


def cmd_live(args):
    """Profile live Minecraft via Viewfinder MCP (wall_ms, FPS, scatter, RTGI, unrecorded fragment ms)."""
    sys.path.insert(0, str(ROOT / "tools"))
    from viewfinder_benchmark import Viewfinder

    vf = Viewfinder()
    def raw(name, **kw):
        return vf.rpc("tools/call", {"name": name, "arguments": kw}).get("structuredContent", {})

    if args.reload:
        raw("reload_shaders")
    raw("run_actions", actions=[{"type": "wait_frames", "frames": args.warmup, "maxSeconds": 30}])
    p1 = raw("profile_frames", frames=args.frames, maxSeconds=25, includeSamples=True)
    p2 = raw("profile_frames", frames=args.frames, maxSeconds=25, includeSamples=True)
    w1 = p1["request"]["executionMillis"] / max(p1["framesCaptured"], 1)
    w2 = p2["request"]["executionMillis"] / max(p2["framesCaptured"], 1)
    wall = 0.5 * (w1 + w2)
    passes = p2["passes"]
    fc = max(p2["framesCaptured"], 1)
    rec = sum(sum(v.get("samples", [])) / fc / 1e6 for v in passes.values())
    sc = sum(sum(v.get("samples", [])) / fc / 1e6 for k, v in passes.items() if k.startswith("prepare1_"))
    rt = sum(sum(v.get("samples", [])) / fc / 1e6 for k, v in passes.items() if k.startswith("deferred"))
    sh = sum(sum(v.get("samples", [])) / fc / 1e6 for k, v in passes.items() if k.startswith("Shadow "))
    print(f"Live MC: wall={wall:.2f} ms ({1000.0/wall:.1f} FPS, ±{abs(w1-w2):.2f}) | rec={rec:.2f} | frag_unrec={wall-rec:.2f} | sc={sc:.2f} | rtgi={rt:.2f} | shd={sh:.2f} | TDP={read_power()}")
    if args.nan:
        nans = raw("find_nan_source")
        print(f"  NaN check: {nans.get('message')}")


def cmd_ab_git(args):
    """Compare working tree against a git commit ref: linear HDR metrics + side-by-side A/B PNG."""
    import subprocess, tempfile
    W, H = map(int, args.size.split("x"))
    names = args.scenes.split(",") if args.scenes else ["Day10_Sunset", "Day20_MultiZ_Sun", "Day16_StormSun", "Day10_Cumulus"]

    # 1. Render CURRENT working tree
    r_new = Renderer(source([], mode="realtime"))
    s_new = Suite(r_new, defines=[], use_scatter=True)
    r_new.accum = r_new.ctx.buffer(reserve=W * H * 16)
    r_new.accum.bind_to_storage_buffer(1)
    new_hdr, new_rgb = {}, {}
    for nm in names:
        sc = SCENES[nm]
        for idx, tn in enumerate(r_new.textures): r_new.textures[tn].use(idx)
        set_camera(r_new, sc); set_weather(r_new, sc)
        s_new.bake(0); s_new.bake_scatter(sc, cold=True)
        for idx, tn in enumerate(r_new.textures): r_new.textures[tn].use(idx)
        set_camera(r_new, sc); set_weather(r_new, sc)
        data = r_new.dispatch(W * H, stage_id=7, samples=args.spp, resolution=(W, H), exposure=sc["exposure"])
        new_hdr[nm] = np.frombuffer(r_new.accum.read(), np.float32).reshape(H, W, 4).copy()
        new_rgb[nm] = np.clip(data[:, :3].reshape(H, W, 3) * 255.0, 0, 255).astype(np.uint8)
    r_new.ctx.release()

    # 2. Export git ref shaders into temp worktree and render REF
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["git", "worktree", "add", "--detach", td, args.ref], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            ref_shaders = Path(td) / "shaders"
            old_root = check.ROOT
            check.ROOT = ref_shaders
            import clouds as clouds_mod
            import runtime as runtime_mod
            clouds_mod.SHADERS = ref_shaders
            runtime_mod.SHADERS = ref_shaders
            r_ref = Renderer(clouds_mod.source([], mode="realtime"))
            s_ref = clouds_mod.Suite(r_ref, defines=[], use_scatter=True)
            r_ref.accum = r_ref.ctx.buffer(reserve=W * H * 16)
            r_ref.accum.bind_to_storage_buffer(1)
            ref_hdr, ref_rgb = {}, {}
            for nm in names:
                sc = SCENES[nm]
                for idx, tn in enumerate(r_ref.textures): r_ref.textures[tn].use(idx)
                set_camera(r_ref, sc); set_weather(r_ref, sc)
                s_ref.bake(0); s_ref.bake_scatter(sc, cold=True)
                for idx, tn in enumerate(r_ref.textures): r_ref.textures[tn].use(idx)
                set_camera(r_ref, sc); set_weather(r_ref, sc)
                data = r_ref.dispatch(W * H, stage_id=7, samples=args.spp, resolution=(W, H), exposure=sc["exposure"])
                ref_hdr[nm] = np.frombuffer(r_ref.accum.read(), np.float32).reshape(H, W, 4).copy()
                ref_rgb[nm] = np.clip(data[:, :3].reshape(H, W, 3) * 255.0, 0, 255).astype(np.uint8)
            r_ref.ctx.release()
            check.ROOT = old_root
            clouds_mod.SHADERS = old_root
            runtime_mod.SHADERS = old_root
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", td], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    luma_w = np.array([0.2627, 0.6780, 0.0593], dtype=np.float32)
    print(f"=== A/B HDR Comparison: REF ({args.ref}) vs WORKING TREE ({W}x{H}, {args.spp} spp) ===")
    rows = []
    for nm in names:
        a0, a1 = ref_hdr[nm], new_hdr[nm]
        y0 = (a0[..., :3] * luma_w).sum(axis=-1)
        y1 = (a1[..., :3] * luma_w).sum(axis=-1)
        mask = a0[..., 3] > 0.15
        rel = np.abs(y1[mask] - y0[mask]) / np.maximum(y0[mask], 1e-4)
        ratio = y1[mask] / np.maximum(y0[mask], 1e-4)
        dark_edge = float((ratio < 0.72).mean() * 100.0) if mask.any() else 0.0
        nans = int((~np.isfinite(a1)).sum())
        print(f"  {nm:18s}: med_ratio={np.median(ratio):.4f}  p50_rel={np.median(rel)*100:5.2f}%  p95_rel={np.percentile(rel,95)*100:5.2f}%  dark<0.72={dark_edge:4.2f}%  NaN={nans}")
        rows.append(np.concatenate([ref_rgb[nm], new_rgb[nm]], axis=1))
    if args.out:
        sheet = np.concatenate(rows, axis=0)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_png(out, sheet)
        print(f"Saved A/B sheet (LEFT={args.ref} | RIGHT=NEW): {out} ({sheet.shape[1]}x{sheet.shape[0]})")


def main():
    ap = argparse.ArgumentParser(description="Photon cloud GPU benchmark, ablation, audit & render CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gpu = sub.add_parser("gpu", help="Wave32 Iris-equivalent GPU benchmark across scenes")
    p_gpu.add_argument("--scenes", default="", help="Comma-separated scene names")

    p_ab = sub.add_parser("ablate", help="Toggle d1_clouds features to isolate GPU bottlenecks")
    p_ab.add_argument("--scene", default="Day10_Sunset_Hz", choices=sorted(SCENES.keys()))
    p_ab.add_argument("--res", default="960x540")

    p_au = sub.add_parser("audit", help="Run Suite.verify() and 3D column geometry audit")
    p_au.add_argument("--scene", default="Day16_Storm", choices=sorted(SCENES.keys()))

    p_rn = sub.add_parser("render", help="Render 2x2 contact sheet")
    p_rn.add_argument("preset", choices=["cb_showcase", "sunset_360", "catalog_high", "catalog_dry", "catalog_front", "catalog_storm"])
    p_rn.add_argument("--out", required=True)
    p_rn.add_argument("--spp", type=int, default=4)
    p_rn.add_argument("--size", default="800x450")

    p_lv = sub.add_parser("live", help="Profile live Minecraft via Viewfinder MCP")
    p_lv.add_argument("--frames", type=int, default=45)
    p_lv.add_argument("--warmup", type=int, default=45)
    p_lv.add_argument("--reload", action="store_true")
    p_lv.add_argument("--nan", action="store_true")

    p_df = sub.add_parser("ab_git", help="A/B linear HDR diff & side-by-side PNG vs git commit ref")
    p_df.add_argument("--ref", default="HEAD")
    p_df.add_argument("--scenes", default="")
    p_df.add_argument("--spp", type=int, default=4)
    p_df.add_argument("--size", default="800x450")
    p_df.add_argument("--out", default="")

    args = ap.parse_args()
    {"gpu": cmd_gpu, "ablate": cmd_ablate, "audit": cmd_audit, "render": cmd_render, "live": cmd_live, "ab_git": cmd_ab_git}[args.cmd](args)


if __name__ == "__main__":
    main()
