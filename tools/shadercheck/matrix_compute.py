#!/usr/bin/env python3
"""Compute/fragment-focused static shader matrix."""
import itertools
import os
import subprocess
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
CHECK = str(HERE / "check.py")

FILES = [
    ("/world0/deferred1_a.csh", "comp"),
    ("/world-1/deferred1_a.csh", "comp"),
    ("/world1/deferred1_a.csh", "comp"),
    ("/world0/deferred1_b.csh", "comp"),
    ("/world-1/deferred1_b.csh", "comp"),
    ("/world1/deferred1_b.csh", "comp"),
    ("/world0/deferred1_c.csh", "comp"),
    ("/world-1/deferred1_c.csh", "comp"),
    ("/world1/deferred1_c.csh", "comp"),
    ("/world0/deferred1_d.csh", "comp"),
    ("/world-1/deferred1_d.csh", "comp"),
    ("/world1/deferred1_d.csh", "comp"),
    ("/world0/deferred1_e.csh", "comp"),
    ("/world-1/deferred1_e.csh", "comp"),
    ("/world1/deferred1_e.csh", "comp"),
    ("/world0/deferred1_f.csh", "comp"),
    ("/world-1/deferred1_f.csh", "comp"),
    ("/world1/deferred1_f.csh", "comp"),
    ("/world0/deferred2_a.csh", "comp"),
    ("/world0/deferred2_b.csh", "comp"),
    ("/world0/deferred2_c.csh", "comp"),
    ("/world0/deferred3_a.csh", "comp"),
    ("/world0/deferred3_b.csh", "comp"),
    ("/world0/deferred3_c.csh", "comp"),
    ("/world0/deferred3_d.csh", "comp"),
    ("/world0/deferred1.fsh", "frag"),
    ("/world0/deferred2.fsh", "frag"),
    ("/world0/deferred3.fsh", "frag"),
    ("/world0/deferred4.fsh", "frag"),
    ("/world0/composite_a.csh", "comp"),
    ("/world0/composite_b.csh", "comp"),
    ("/world0/composite1.fsh", "frag"),
    ("/world0/composite4.vsh", "vert"),
    ("/world0/composite4.fsh", "frag"),
    ("/world0/final.fsh", "frag"),
    ("/world0/gbuffers_water.fsh", "frag"),
    ("/world0/gbuffers_terrain_solid.fsh", "frag"),
    ("/world0/shadow.fsh", "frag"),
    ("/world0/shadow.vsh", "vert"),
    ("/world-1/deferred4.fsh", "frag"),
    ("/world-1/composite_a.csh", "comp"),
    ("/world-1/composite_b.csh", "comp"),
    ("/world-1/composite1.fsh", "frag"),
    ("/world-1/composite4.fsh", "frag"),
    ("/world1/deferred4.fsh", "frag"),
    ("/world1/composite_a.csh", "comp"),
    ("/world1/composite_b.csh", "comp"),
    ("/world1/composite1.fsh", "frag"),
    ("/world1/composite4.fsh", "frag"),
    ("/world0/gbuffers_textured.fsh", "frag"),
]

VARIANTS = {
    "default": [],
    "reflections_off": ["!ENVIRONMENT_REFLECTIONS", "!SKY_REFLECTIONS"],
    "reflections_rough": ["ENVIRONMENT_REFLECTIONS", "SKY_REFLECTIONS", "SSR_ROUGHNESS_SUPPORT"],
    "reflections_off_phys_off": ["!ENVIRONMENT_REFLECTIONS", "!PHYSICAL_BSDF_ENERGY_COMP"],
    "normal_map": ["NORMAL_MAPPING"],
    "taau": ["TAAU", "TAAU_RENDER_SCALE=0.75"],
    "taau_50": ["TAAU", "TAAU_RENDER_SCALE=0.50"],
    "taa_off": ["!TAA"],
    "normal_taau": ["NORMAL_MAPPING", "TAAU", "TAAU_RENDER_SCALE=0.75"],
    "res0_8rays": ["RTGI_RESOLUTION=0", "RTGI_RAY_COUNT=8", "RT_CLIPMAP_SIZE=128"],
    "res2_8rays": ["RTGI_RESOLUTION=2", "RTGI_RAY_COUNT=8", "RT_CLIPMAP_SIZE=128"],
    "emitter_reference": ["!RTGI_EMITTER_SAMPLING", "RTGI_MAX_RADIANCE=0.0"],
    "restir_off": ["!RTGI_RESTIR_DI"],
    "restir_gi_off": ["!RTGI_RESTIR_GI"],
    "restir_both_off": ["!RTGI_RESTIR_DI", "!RTGI_RESTIR_GI"],
    "world_cache_off": ["!RTGI_WORLD_CACHE"],
    "no_vl": ["!VL"],
    "froxel_low": ["VL", "FROXEL_QUALITY=0"],
    "froxel_ultra": ["VL", "FROXEL_QUALITY=3", "AIR_FOG_COLORED_LIGHT_SHAFTS"],
    "colorwheel": ["+COLORWHEEL"],
    "dh": ["+DISTANT_HORIZONS"],
    "voxy": ["+VOXY"],
    "vulkan_intel": ["+IRIS_VULKAN", "+MC_GL_VENDOR_INTEL"],
    "clipmap_64": ["RT_CLIPMAP_SIZE=64"],
    "clipmap_96": ["RT_CLIPMAP_SIZE=96"],
    "clipmap_256": ["RT_CLIPMAP_SIZE=256"],
    "clipmap_384": ["RT_CLIPMAP_SIZE=384"],
    "rt_ao_off": ["RT_AO_STRENGTH=0.00"],
    "rt_ao_8rays": ["RT_AO_RAYS=8", "RT_AO_RADIUS=2.00"],
    "exposure_histogram": ["AUTO_EXPOSURE=AUTO_EXPOSURE_HISTOGRAM"],
    "ssr_zero_refine": ["SSR_REFINEMENT_STEPS=0"],
    "profile_low": [
        "RTGI_RESOLUTION=0", "RTGI_RAY_COUNT=1", "PT_BOUNCES=1", "RT_CLIPMAP_SIZE=96",
        "!RTGI_RESTIR_DI", "!RTGI_RESTIR_GI", "!RTGI_WORLD_CACHE",
        "RT_AO_STRENGTH=0.00", "RT_AO_RAYS=2", "!SHADOW_COLOR", "!SHADOW_VPS",
        "!SHADOW_SSRT", "!VL", "!ENVIRONMENT_REFLECTIONS",
    ],
    "profile_screenshot": [
        "RTGI_RESOLUTION=2", "RTGI_RAY_COUNT=8", "PT_BOUNCES=3", "RT_CLIPMAP_SIZE=384",
        "RTGI_MAX_RADIANCE=48.0", "RTGI_SPP_CAP=255", "RTGI_MIN_ACCUM=0.0",
        "RTGI_ADAPT_STRENGTH=0.0", "RTGI_FILTER_PHI=6.0",
        "RTGI_VOXELIZE_ENTITIES=1", "RT_AO_STRENGTH=1.00", "RT_AO_RAYS=8",
        "AIR_FOG_COLORED_LIGHT_SHAFTS", "WATER_CAUSTICS", "SSR_RAY_COUNT=4",
        "CLOUDS_TEMPORAL_UPSCALING=2",
    ],
}

def main():
    env = os.environ.copy()
    env.setdefault("NO_INJECT", "shadowtex0")
    failures = []
    total = 0
    for (f, st), (name, defs) in itertools.product(FILES, VARIANTS.items()):
        total += 1
        p = subprocess.run(
            [sys.executable, CHECK, f, st] + defs,
            capture_output=True, text=True, env=env,
        )
        out = p.stdout + p.stderr
        if p.returncode != 0 or "ERROR" in out or "Traceback" in out:
            failures.append((f, st, name, defs, out.strip()[:600]))
    print(f"total {total} fail {len(failures)}")
    for f, st, name, defs, out in failures:
        print(f"\n--- {f} {st} {name} {defs} ---\n{out}")
    return 1 if failures else 0

if __name__ == "__main__":
    raise SystemExit(main())
