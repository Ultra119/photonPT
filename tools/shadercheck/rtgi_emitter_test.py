#!/usr/bin/env python3
"""Check the emitter index dispatch layout and the matched MIS estimator."""

import math
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from check import GLSLANG, ROOT, build
from properties_lint import preprocess_properties


GRIDS = (64, 96, 128, 192, 256, 384, 512)
WORLDS = ("world0", "world-1", "world1")
PASSES = "abcdefg"


def layout(side):
    dims = (side // 8, min(side, 128) // 8, side // 8)
    levels = [dims]
    while dims != (1, 1, 1):
        dims = tuple((n + 1) // 2 for n in dims)
        levels.append(dims)
    return levels


def parse_properties(props):
    return dict(tuple(s.strip() for s in line.split("=", 1))
                for line in props.splitlines() if "=" in line and not line.startswith("#"))


def check_dispatch():
    dispatch_pattern = re.compile(
        r"const\s+ivec3\s+workGroups\s*=\s*ivec3\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)"
    )
    checked = 0
    with tempfile.TemporaryDirectory(prefix="rtgi-emitter-") as tmp:
        for side in GRIDS:
            levels = layout(side)
            marks = math.prod(levels[0])
            words = 16 * marks + sum(math.prod(dims) for dims in levels)
            props = parse_properties(preprocess_properties({"RT_CLIPMAP_SIZE": str(side)}))
            assert props["allowConcurrentCompute"] == "false"
            assert props["image.rtgi_emitter_marks_img"].split() == [
                "rtgi_emitter_marks_sampler", "red_integer", "r32ui", "unsigned_int",
                "true", "false", "512", str((marks + 511) // 512),
            ]
            assert props["image.rtgi_emitter_index_img"].split() == [
                "rtgi_emitter_index_sampler", "red_integer", "r32ui", "unsigned_int",
                "false", "false", "1024", str((words + 1023) // 1024),
            ]
            for world in WORLDS:
                observed = []
                for level, suffix in enumerate(PASSES):
                    stem = f"deferred_{suffix}"
                    wrapper = f"/{world}/{stem}.csh"
                    assert (ROOT / wrapper[1:]).is_file()
                    if props.get(f"program.{world}/{stem}.enabled") == "false":
                        break
                    assert level < len(levels), (side, world, level)
                    source = build(wrapper, "comp", [f"RT_CLIPMAP_SIZE={side}"])
                    file = Path(tmp) / f"{world}_{side}_{stem}.comp"
                    file.write_text(source, encoding="utf-8")
                    compiled = subprocess.run([GLSLANG, str(file)], capture_output=True, text=True)
                    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
                    preprocessed = subprocess.check_output([GLSLANG, "-E", str(file)], text=True)
                    matches = dispatch_pattern.findall(preprocessed)
                    assert len(matches) == 1, (side, world, level, matches)
                    groups = tuple(int(i) for i in matches[0])
                    if level == 0:
                        assert groups == levels[0]
                    else:
                        assert groups[1:] == (1, 1) and 64 * groups[0] >= math.prod(levels[level])
                    observed.append(level)
                    checked += 1
                assert observed == list(range(len(levels))), (side, world, observed)
    disabled = parse_properties(preprocess_properties({}, {"RTGI_EMITTER_SAMPLING"}))
    assert not any(key.startswith("image.rtgi_emitter_") for key in disabled)
    for world in WORLDS:
        assert disabled[f"program.{world}/deferred_a.enabled"] == "false"
    return checked


def check_energy():
    rng = np.random.default_rng(128)
    uv = rng.random((200_000, 2)) - 0.5
    r2 = (uv * uv).sum(axis=1)
    # A unit square faces a diffuse receiver. Its plane has area density 1.
    for distance in (2.0, 5.0, 10.0, 20.0, 40.0):
        d2 = distance * distance + r2
        cosine = distance / np.sqrt(d2)
        area_pdf = d2 / cosine
        bsdf_pdf = cosine / math.pi
        exact = bsdf_pdf / area_pdf
        for rays in (1, 2, 8):
            light_weight = area_pdf**2 / (area_pdf**2 + (rays * bsdf_pdf)**2)
            bsdf_weight = (rays * bsdf_pdf)**2 / (area_pdf**2 + (rays * bsdf_pdf)**2)
            direct = light_weight * exact
            hit_integral = bsdf_weight * exact
            np.testing.assert_allclose(direct + hit_integral, exact, rtol=1e-14)

        if distance >= 10.0:
            # Compare the area estimate to the Bernoulli variance of a cosine
            # ray's emitter hit at the same receiver.
            p = exact.mean()
            assert exact.var() < 0.01 * p * (1.0 - p)


if __name__ == "__main__":
    dispatches = check_dispatch()
    check_energy()
    print(f"RTGI emitter index OK: {dispatches} dispatches, allocation, disabling and MIS energy")
