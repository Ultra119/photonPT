"""Generate/audit shaders/realtime.properties for Iris 26.4+ from shaders/settings.glsl."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "shaders"

# Structural options and hot inner-loop cloud knobs (CLOUDS_* excluded so
# deferred2_c stays at 128 VGPR / 8 subgroups per SIMD on RADV).
EXCLUDED = {
    "INFO", "DEBUG_VIEW", "GI_DEBUG", "PT_BOUNCES", "RT_CLIPMAP_SIZE",
    "RTGI_RAY_COUNT", "RTGI_RESOLUTION", "CLOUDS_PT_BOUNCES", "CLOUDS_TEMPORAL_UPSCALING",
    "RT_AO_RAYS", "CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H",
    "CLOUDS_VOLUMETRIC_PRIMARY_STEPS_Z", "CLOUDS_VOLUMETRIC_SUN_STEPS",
    "FROXEL_QUALITY", "TEXTURE_FORMAT", "TAAU_RENDER_SCALE", "HISTOGRAM_BINS",
    "WEATHER_TEMPERATURE_BIAS", "WEATHER_HUMIDITY_BIAS", "WEATHER_WIND_BIAS",
    "CLOUD_SHADOWS_INTENSITY", "AURORA_CLOUD_LIGHTING",
}


def main():
    settings_text = (ROOT / "settings.glsl").read_text(encoding="utf-8")
    opt_re = re.compile(r"^\s*#define\s+([A-Z][A-Z0-9_]*)\s+([^\s/]+)\s*//\s*\[([^\]]+)\]", re.M)
    candidates = []
    for m in opt_re.finditer(settings_text):
        name, vals_str = m.group(1), m.group(3)
        vals = vals_str.split()
        is_int = all(re.fullmatch(r"-?\d+", v) for v in vals)
        is_float = not is_int and all(re.fullmatch(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", v) for v in vals)
        if is_int:
            candidates.append((name, "int"))
        elif is_float:
            candidates.append((name, "float"))

    all_files = (
        list(ROOT.rglob("*.glsl")) + list(ROOT.rglob("*.fsh"))
        + list(ROOT.rglob("*.vsh")) + list(ROOT.rglob("*.csh"))
        + list(ROOT.rglob("*.gsh")) + [ROOT / "shaders.properties"]
    )
    pp_used, const_used, macro_used, prop_used = set(), set(), set(), set()

    for f in all_files:
        if f.name == "settings.glsl":
            continue
        flat = re.sub(r"\\\r?\n", " ", f.read_text(encoding="utf-8", errors="ignore"))
        if f.name == "shaders.properties":
            for line in flat.splitlines():
                s = line.strip()
                if s.startswith("#if") or s.startswith("#elif"):
                    prop_used.update(re.findall(r"\b[A-Z][A-Z0-9_]*\b", s))
            continue
        for cm in re.finditer(r"\bconst\b[^;]+;", flat):
            const_used.update(re.findall(r"\b[A-Z][A-Z0-9_]*\b", cm.group(0)))
        for am in re.finditer(r"\b(?:shared|in|out|uniform|float|vec[234]|int|ivec[234]|uint|uvec[234]|bool)\b[^;]*\[([^\]]+)\]", flat):
            const_used.update(re.findall(r"\b[A-Z][A-Z0-9_]*\b", am.group(1)))
        for line in flat.splitlines():
            s = line.strip()
            if s.startswith("#if") or s.startswith("#elif"):
                pp_used.update(re.findall(r"\b[A-Z][A-Z0-9_]*\b", s))
            elif s.startswith("#define"):
                parts = s.split(None, 2)
                if len(parts) >= 3:
                    macro_used.update(re.findall(r"\b[A-Z][A-Z0-9_]*\b", parts[2]))

    for line in settings_text.splitlines():
        s = line.strip()
        if s.startswith("#if") or s.startswith("#elif"):
            pp_used.update(re.findall(r"\b[A-Z][A-Z0-9_]*\b", s))
        elif re.match(r"const\s+", s):
            const_used.update(re.findall(r"\b[A-Z][A-Z0-9_]*\b", s))

    safe = [
        (name, typ)
        for name, typ in candidates
        if name not in EXCLUDED
        and not name.startswith("CLOUDS_")
        and name not in pp_used
        and name not in const_used
        and name not in prop_used
        and name not in macro_used
    ]

    lines = [
        "# Iris 26.4+ Realtime Settings (instant slider updates without shader reload).",
        "# Ignored cleanly by Iris 1.8 / OpenGL.",
        "# Hot inner-loop cloud raymarch knobs (CLOUDS_*) are intentionally excluded to",
        "# keep deferred2_c at 128 VGPR / 8 subgroups per SIMD on RADV.",
        "",
    ] + [f"{name} = {typ}" for name, typ in safe] + [""]
    out = ROOT / "realtime.properties"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out} ({len(safe)} options)")


if __name__ == "__main__":
    main()
