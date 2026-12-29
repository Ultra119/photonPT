#!/usr/bin/env python3
"""Static and numeric regression checks for Phase 5 stage contracts (I4-I14)."""
from __future__ import annotations

import math
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHADERS = ROOT / "shaders"


def read(rel: str) -> str:
    return (SHADERS / rel).read_text(encoding="utf-8")


def ray_box_exit_unit(origin: np.ndarray, direction: np.ndarray, eps: float = 1e-6) -> float:
    target = np.where(direction >= 0.0, 1.0, 0.0)
    active = np.abs(direction) > eps
    safe_dir = np.where(active, direction, 1.0)
    dist = np.where(active, (target - origin) / safe_dir, 1e6)
    return max(0.0, float(np.min(dist)))


def test_unit_box_exit() -> None:
    origin = np.array([0.25, 0.75, 0.4])
    # Exact distance to lower boundary x=0 when moving in -X must be 0.25,
    # never 1.25 (as produced by abs(sign(dir) - origin)).
    assert math.isclose(ray_box_exit_unit(origin, np.array([-1.0, 0.0, 0.0])), 0.25, abs_tol=1e-9)
    assert math.isclose(ray_box_exit_unit(origin, np.array([1.0, 0.0, 0.0])), 0.75, abs_tol=1e-9)
    assert math.isclose(ray_box_exit_unit(origin, np.array([0.0, -1.0, 0.0])), 0.75, abs_tol=1e-9)
    assert math.isclose(ray_box_exit_unit(origin, np.array([0.0, 0.0, -1.0])), 0.4, abs_tol=1e-9)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                d = np.array([sx * 0.3, sy * 0.5, sz * 0.8])
                d /= np.linalg.norm(d)
                t = ray_box_exit_unit(origin, d)
                end = origin + t * d
                assert np.all(end >= -1e-7) and np.all(end <= 1.0 + 1e-7)
                assert np.any(np.isclose(end, 0.0, atol=1e-6) | np.isclose(end, 1.0, atol=1e-6))


def test_ssrt_step_sum() -> None:
    # Geometric step schedule starting at initial_step_scale must sum to ray_length.
    for step_count in (4, 8, 12, 16):
        ray_length = 0.73
        step_ratio = 2.0
        step_length = ray_length * (step_ratio - 1.0) / (step_ratio ** step_count - 1.0)
        total = 0.0
        for _ in range(step_count):
            total += step_length
            step_length *= step_ratio
        assert math.isclose(total, ray_length, rel_tol=1e-12)


def test_histogram_bounds() -> None:
    bins = 32
    for value in (0.0, 1e-9, 0.5, 1.0, 31.0, 31.99, 1e9):
        bin_f = min(bins * max(0.0, min(1.0, value)), float(bins - 1))
        bin0 = min(int(bin_f), bins - 1)
        bin1 = min(bin0 + 1, bins - 1)
        assert 0 <= bin0 < bins
        assert 0 <= bin1 < bins


def test_finite_bsdf_and_tbn() -> None:
    # GGX at roughness=0, NoH=1 must stay finite.
    alpha_sq = max(0.0, 1e-6)
    denom = max(1.0 - 1.0 + 1.0 * alpha_sq, 1e-4)
    d = alpha_sq / (math.pi * denom * denom)
    assert math.isfinite(d) and d > 0.0

    # Halfway normalization at LoV = -1 must stay finite.
    halfway_norm = 1.0 / math.sqrt(max(2.0 * (-1.0) + 2.0, 1e-6))
    assert math.isfinite(halfway_norm)

    # TBN basis at exact -Y and +Y normals must be finite and orthonormal.
    for n in (np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])):
        t = np.array([1.0, 0.0, 0.0]) if abs(n[1]) > 0.999 else np.cross(np.array([0.0, 1.0, 0.0]), n)
        t = t / np.linalg.norm(t)
        b = np.cross(t, n)
        b = b / np.linalg.norm(b)
        assert np.all(np.isfinite(t)) and np.all(np.isfinite(b))
        assert abs(float(np.dot(t, n))) < 1e-6
        assert abs(float(np.dot(b, n))) < 1e-6
        assert abs(float(np.dot(t, b))) < 1e-6

    # Cloud apparent distance sentinel must be finite in IEEE binary16.
    assert np.isfinite(np.float16(60000.0))


def test_shader_contracts() -> list[str]:
    failures: list[str] = []

    # I13: shadowHardwareFiltering1=true requires shadowtex1 to be sampler2DShadow everywhere.
    for path in SHADERS.rglob("*"):
        if path.suffix in {".glsl", ".fsh", ".vsh", ".csh"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            if re.search(r"\buniform\s+sampler2D\s+shadowtex1\b", text):
                failures.append(f"I13: non-shadow sampler2D shadowtex1 in {path.relative_to(ROOT)}")

    # I7: exposure histogram uses Rec.2020 luminance and clamped bin1 in compute pass.
    c4_hist = read("program/post/c4_histogram_build.csh")
    if "luminance_weights_ap1" in c4_hist:
        failures.append("I7: histogram exposure still uses AP1 weights on Rec.2020 HDR")
    if "min(bin0 + 1u, uint(HISTOGRAM_BINS - 1))" not in c4_hist:
        failures.append("I7: histogram bin1 upper-bound clamp missing")
    c4_solve = read("program/post/c4_camera_solve.csh")
    if "camera_state.exposure = final_exp;" not in c4_solve:
        failures.append("I7: c4_camera_solve missing camera_state.exposure write")

    # I8: refraction validates depth in scaled framebuffer domain; froxel inject uses comparison shadowtex1.
    c1 = read("program/c1_blend_layers.fsh")
    if "texture(depthtex1, refracted_uv)" in c1:
        failures.append("I8: refraction still samples depthtex1 in unscaled projection UV")
    if "z_refracted >= -front_position_view.z" not in c1:
        failures.append("I8: refraction linear-depth validation missing")
    froxel_inject = read("program/fog/froxel_inject.csh")
    if "uniform sampler2DShadow shadowtex1;" not in froxel_inject:
        failures.append("I8/I13: froxel_inject comparison shadowtex1 missing")

    # I9: Voxy injects these bindings even when a patch already declares them.
    # Only the arrays are JSON literals before Iris preprocesses voxy.json.
    voxy_config = read("program/voxy.json")
    bindings = set()
    for key in ("uniforms", "samplers"):
        array = re.search(rf'"{key}"\s*:\s*\[([^]]*)\]', voxy_config)
        if not array:
            failures.append(f"I9: missing Voxy {key} list")
            continue
        bindings.update(re.findall(r'"(\w+)"', array.group(1)))
    for rel in ("program/voxy_opaque.glsl", "program/voxy_translucent.glsl"):
        src = read(rel)
        declared = set(re.findall(r"^\s*uniform\s+\w+\s+(\w+)", src, re.M))
        for name in sorted(bindings & declared):
            failures.append(f"I9: {rel} redeclares Voxy binding {name} from voxy.json")
        if "max(parameters.customId - 10000u, 0u)" in src:
            failures.append(f"I9: unsigned customId underflow in {rel}")
    if "min_of(gbuffer_data) > eps" in c1:
        failures.append("I9: Voxy water check still rejects zero lightmap/tint channels")
    for rel in ("program/voxy_translucent.glsl", "program/dh_water.fsh"):
        src = read(rel)
        if "shadows *= cloud_shadows;" in src:
            failures.append(f"I9: duplicate cloud_shadows multiplication in {rel}")
    if "fragment_color.rgb = (fragment_color.rgb * fog.a + fog.rgb) * alpha;" not in read("program/voxy_translucent.glsl"):
        failures.append("I9: voxy_translucent must premultiply RGB and fog by alpha")
    if "* fragment_color.a;" not in read("program/dh_water.fsh"):
        failures.append("I9: dh_water must premultiply RGB and fog by alpha")

    # I10: SSR Fresnel MoV, geometric hemisphere gate, jittered hit unproject, initialized final_depth.
    spec = read("include/lighting/specular_lighting.glsl")
    if "fresnel_dielectric(MoV" not in spec or "dot(flat_normal, ray_dir) <= 0.0" not in spec:
        failures.append("I10: rough SSR Fresnel MoV or geometric hemisphere gate missing")
    if "screen_to_view_space(\n            SSRT_PROJECTION_MATRIX_INVERSE,\n            hit_pos,\n            false" in spec:
        failures.append("I10: trace_specular_ray still unprojects jittered hit_pos with handle_jitter=false")
    raytracer = read("include/misc/raytracer.glsl")
    if "float final_depth;" in raytracer or "ray_box_exit_unit" not in raytracer:
        failures.append("I10/I14: raytracer uninitialized final_depth or legacy box exit remains")

    # I11: Cloud FP16 sentinel and halfway_norm guards.
    for rel in ("program/d1_clouds.fsh", "program/d2_clouds_upscaling.fsh"):
        if "clouds_data.x = 1e6" in read(rel):
            failures.append(f"I11: FP16 overflow sentinel 1e6 in {rel}")
    for rel in (
        "program/d4_deferred_shading.fsh",
        "program/gbuffers_all_translucent.fsh",
        "program/dh_water.fsh",
        "program/voxy_translucent.glsl",
        "include/misc/distant_water.glsl",
    ):
        if "inversesqrt(2.0 * LoV + 2.0)" in read(rel):
            failures.append(f"I11: unguarded halfway_norm in {rel}")

    # I14: 3D tangent-plane PCF gates colored/water transmission on visible taps and SSRT fixes.
    pcss = read("include/lighting/shadows/pcss.glsl")
    if ("vec3 shadow_pcf_3d(" not in pcss
            or "if (color_caustics_weight > eps && vis > eps && in_bounds" not in pcss
            or "avg_shadow *= mix(vec3(1.0), 4.0 * sc.rgb, color_caustics_weight);" not in pcss):
        failures.append("I14: shadow_pcf_3d must gate colored/water transmission on visible in-bounds taps")
    ssrt = read("include/lighting/shadows/ssrt.glsl")
    # The reciprocal-depth marcher clips in screen XY before applying its Z limit.
    screen_clip = all(expr in ssrt for expr in (
        "box_target = step(vec2(0.0), dir_xy)",
        "active_axis = greaterThan(abs(dir_xy), vec2(eps))",
        "safe_dir = mix(vec2(1.0), dir_xy, active_axis)",
        "mix(vec2(1e6), (box_target - ray_origin_screen.xy) / safe_dir, active_axis)",
        "ray_length = max0(min_of(box_dist))",
    ))
    if not screen_clip or re.search(r"\bexit_pos\s*=\s*ray_origin_view\b", ssrt):
        failures.append("I14: ssrt box exit or exit_pos domain bug remains")

    # TAA: no double Reinhard in neighborhood_clipping, proper RENDERTARGETS order.
    c4_fsh = read("program/c4_taa_exposure.fsh")
    if "e = rgb_to_ycocg(reinhard(e));" in c4_fsh:
        failures.append("TAA: neighborhood_clipping must not apply reinhard() twice to current_color")
    if c4_fsh.find("/* RENDERTARGETS: 0,5 */") > c4_fsh.find("/* RENDERTARGETS: 0,5,15 */"):
        failures.append("TAA: base RENDERTARGETS 0,5 must precede #ifdef TAA RENDERTARGETS 0,5,15")

    # Clouds: smooth disocclusion fallback, no history.z blue corruption, D3 always writes cloud occluder depth.
    d2 = read("program/d2_clouds_upscaling.fsh")
    reset = re.search(r"if\s*\(disocclusion\)\s*\{([^{}]*)\}", d2)
    if (not reset or "history = spatial_smooth;" not in reset[1]
            or "history_data = vec3(apparent_distance, 0.0, ambient_scattering);" not in reset[1]
            or "history.z = ambient_scattering;" in d2):
        failures.append("Clouds: d2_clouds_upscaling must use smooth fallback and write history_data.z on disocclusion")
    d3 = read("program/d3_ao.fsh")
    if d3.find("ambient_history_data.x =") > d3.find("if (RT_AO_STRENGTH <= 0.0"):
        failures.append("Clouds/AO: d3_ao must write cloud occluder depth before RT_AO_STRENGTH early exit")

    # Sunlight RTGI: non-negative atmosphere post-processing, sanitized sky_map, colored glass bounce, grazing chord.
    atmo = read("include/sky/atmosphere.glsl")
    if "return max0(atmosphere);" not in atmo:
        failures.append("RTGI/Sky: atmosphere_post_processing must clamp negative saturation-boost channels")
    pt = read("include/lighting/rt/path_trace.glsl")
    if "vec3 voxel_sun_visibility(" not in pt or "blocker.transmittance" not in pt:
        failures.append("RTGI/Glass: voxel_sun_visibility must propagate colored transmittance")
    if "min(SUN_INDIRECT_BOOST, max(1.0, 0.92 / albedo_peak))" not in pt:
        failures.append("RTGI/Sun: SUN_INDIRECT_BOOST must be energy-capped against albedo_peak")
    for rel in (
        "program/rtgi/rtgi_temporal.csh",
        "program/rtgi/rtgi_filter.csh",
        "include/lighting/diffuse_lighting.glsl",
    ):
        if "0.15);" in read(rel):
            failures.append(f"RTGI/Grazing: grazing clamp 0.15 still present in {rel}")
    mat = read("include/surface/material.glsl")
    if "albedo_sqrt" in mat or "vec3(0.75) * isolate_hue" in mat or "vec3(0.20) * (0.1 + 0.9 * hsl.z)" in mat:
        failures.append("I4: hardcoded emission in material.glsl must be tinted with material.albedo")

    # Lighting parity: shared night sky grade, colortex4 L1 SH rows, unified D4/forward fallback, no End 0.1x split.
    proj = read("include/sky/projection.glsl")
    d0 = read("program/d0_sky_map.fsh")
    d4_vsh = read("program/d4_deferred_shading.vsh")
    diffuse = read("include/lighting/diffuse_lighting.glsl")
    if "vec3 apply_night_sky_grade(" not in proj or "apply_night_sky_grade(" not in pt or "apply_night_sky_grade(" not in d0:
        failures.append("Parity: apply_night_sky_grade must be shared by projection.glsl, d0_sky_map.fsh, and path_trace.glsl")
    if "integrate_sky_map_hemisphere(" in d4_vsh:
        failures.append("Parity: d4_deferred_shading.vsh must read baked colortex4 L1 SH instead of re-integrating")
    if "0.1 * ambient_color" in diffuse:
        failures.append("Parity: End fallback must not diverge with 0.1 * ambient_color in forward passes")
    if "lift(max0(NoL), 0.5) * 0.6 + 0.4" in diffuse:
        failures.append("Parity: NO_SHADOW_MAP direct lighting must not add a +0.4 terminator floor")
    if "sample_hand_world_cache(" not in diffuse:
        failures.append("Parity: rtgi_hand must query world cache with L1 SH fallback")
    if ") * RTGI_INTENSITY" not in diffuse.split("vec3 get_diffuse_lighting(", 2)[-1]:
        failures.append("Parity: forward diffuse fallback must scale by RTGI_INTENSITY")

    return failures


def main() -> int:
    test_unit_box_exit()
    test_ssrt_step_sum()
    test_histogram_bounds()
    test_finite_bsdf_and_tbn()
    failures = test_shader_contracts()
    if failures:
        for f in failures:
            print("FAIL", f)
        print(f"Stage contracts: {len(failures)} failure(s)")
        return 1
    print("Stage contracts OK: I4-I14 emission, fallback, exposure, VL/refraction, DH/Voxy, SSR, BSDF, PCSS/SSRT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
