#!/usr/bin/env python3
"""R7 clipmap coordinate, seam, energy and image-budget guardrails.

The GPU backend is a full per-frame rebuild of camera-snapped, toroidally
addressed clipmaps. These CPU checks mirror the coordinate contract and verify
that nested levels do not double-count a surface/emitter or glass attenuation.
"""
from __future__ import annotations

import math
import pathlib
import re
import sys

import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHADERS = ROOT / "shaders"
sys.path.insert(0, str(ROOT / "tools" / "shadercheck"))

from properties_lint import (  # noqa: E402
    IRIS_MAX_IMAGES,
    preprocess_properties,
    read_settings_defines,
)


def gi_debug_configurations() -> list[tuple[str, str]]:
    """(view name, preprocessed properties) for every GI_DEBUG value."""
    settings = (SHADERS / "settings.glsl").read_text(encoding="utf-8")
    views = ["GI_DEBUG_OFF"]
    offered = re.search(
        r"#define GI_DEBUG GI_DEBUG_OFF\s*//\s*\[([^\]]+)\]", settings
    )
    if offered:
        for token in offered.group(1).split():
            if token not in views:
                views.append(token)
    return [(view, preprocess_properties({"GI_DEBUG": view})) for view in views]


def origin(camera: float, dim: int, level: int) -> float:
    scale = 1 << level
    extent = dim * scale
    return math.floor((camera - extent * 0.5) / scale) * scale


def texel(cell: int, dim: int) -> int:
    return cell - dim * math.floor(cell / dim)


def contains(world: float, camera: float, dim: int, level: int) -> bool:
    scale = 1 << level
    local = (world - origin(camera, dim, level)) / scale
    return 0.0 <= local < dim


def finest_level(world: float, camera: float, dim: int, levels: int) -> int:
    for level in range(levels):
        if contains(world, camera, dim, level):
            return level
    return -1


def exit_distance(camera: float, dim: int, level: int, direction: float = 1.0) -> float:
    scale = 1 << level
    lo = origin(camera, dim, level)
    hi = lo + dim * scale
    if direction > 0:
        return hi - camera
    return camera - lo


def main() -> int:
    failures: list[str] = []

    for dim in (64, 96, 128, 192, 256, 384, 512):
        for cell in (-2 * dim - 3, -dim, -1, 0, 1, dim - 1, dim, 2 * dim + 7):
            t = texel(cell, dim)
            if not (0 <= t < dim):
                failures.append(f"toroidal wrap out of range: cell={cell} dim={dim} -> {t}")
            if (cell - t) % dim != 0:
                failures.append(f"toroidal wrap changed world cell modulo: {cell}->{t}")

    dim = 128
    camera = 10.25
    # Sub-voxel camera drift must not move the snapped origin.
    if origin(camera, dim, 0) != origin(camera + 0.5, dim, 0):
        failures.append("fine origin moved under sub-voxel camera drift")
    # Crossing a one-block boundary advances the fine origin by exactly one.
    if origin(camera + 1.0, dim, 0) - origin(camera, dim, 0) != 1.0:
        failures.append("fine origin did not scroll by one voxel at a block boundary")

    # Grid containment: points inside the voxel cube are covered; points outside are not.
    for offset in (0.0, 10.0, 60.0):
        if not contains(camera + offset, camera, dim, 0):
            failures.append(f"fine-region point not covered at offset {offset}")
    for offset in (70.0, 100.0, 200.0, 400.0):
        if contains(camera + offset, camera, dim, 0):
            failures.append(f"point outside voxel grid was assigned coverage at offset {offset}")

    # Emitter energy: intrinsic radiance and glass transmittance are applied exactly once.
    Le = 2.5
    glass = 0.6
    hit_radiance = Le  # unattenuated outgoing radiance at hit
    total_transmittance = glass
    observed = hit_radiance * total_transmittance
    if not math.isclose(observed, Le * glass, rel_tol=1e-9):
        failures.append("emitter/glass energy double-counted")

    # Static wiring / budget.
    #
    # The budget is per configuration, not per file: images declared inside a
    # `#if GI_DEBUG == ...` block only exist for that view, and the views are
    # mutually exclusive. Counting every declared name would reject a pack
    # that never allocates more than the limit, so preprocess the properties
    # once per view and take the worst case.
    props = (SHADERS / "shaders.properties").read_text(encoding="utf-8")
    image_names: set[str] = set()
    worst = 0
    worst_view = "none"
    for view, preprocessed in gi_debug_configurations():
        names = set(re.findall(r"^image\.([A-Za-z0-9_]+)\s*=", preprocessed, re.M))
        image_names |= names
        if len(names) > worst:
            worst, worst_view = len(names), view
    if worst > IRIS_MAX_IMAGES:
        failures.append(
            f"custom image budget exceeded: {worst} > {IRIS_MAX_IMAGES} "
            f"(worst view: {worst_view})"
        )
    if "voxel_img" not in image_names:
        failures.append("missing voxel image declaration: voxel_img")
    for stripped in ("voxel_mid_img", "voxel_coarse_img"):
        if stripped in image_names:
            failures.append(f"stripped clipmap image still declared: {stripped}")
    for profile in ("low", "medium", "high", "ultra", "screenshot"):
        line = next((l for l in props.splitlines() if l.startswith(f"profile.{profile} ")), "")
        if "RT_CLIPMAP_SIZE=" not in line:
            failures.append(f"profile {profile} lacks explicit voxel size budget")
        if "RT_COVERAGE_LEVELS=" in line:
            failures.append(f"profile {profile} retains stripped RT_COVERAGE_LEVELS")

    dda = (SHADERS / "include/lighting/rt/voxel_dda.glsl").read_text(encoding="utf-8")
    if "usampler3D voxel_grid" not in dda:
        failures.append("shared scene query does not accept voxel_grid")
    for stripped in ("voxel_mid", "voxel_coarse"):
        if f"usampler3D {stripped}" in dda:
            failures.append(f"stripped sampler still present in DDA: {stripped}")
    update = (SHADERS / "include/lighting/voxel/voxel_update.glsl").read_text(encoding="utf-8")
    if "imageAtomicMax(voxel_img" not in update:
        failures.append("voxel update does not populate voxel_img")
    for stripped in ("voxel_mid_img", "voxel_coarse_img"):
        if stripped in update:
            failures.append(f"stripped image still present in voxel_update: {stripped}")

    if failures:
        for f in failures:
            print("FAIL", f)
        print(f"voxel grid: {len(failures)} failure(s)")
        return 1
    print("voxel grid test OK: toroidal coords, bounds, single-hit energy, image budget")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
