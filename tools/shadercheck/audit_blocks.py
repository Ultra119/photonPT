#!/usr/bin/env python3
"""Audit vanilla Minecraft blockstates (from latest local client JAR) against shaders/block.properties."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BLOCK_PROPS = ROOT / "shaders" / "block.properties"


def find_latest_mc_jar() -> Path:
    candidates = sorted(
        Path(p)
        for p in glob.glob(
            os.path.expanduser("~/.gradle/caches/fabric-loom/*/minecraft-client.jar")
        )
    )
    if not candidates:
        raise FileNotFoundError("No minecraft-client.jar found in ~/.gradle/caches/fabric-loom/")
    return candidates[-1]


def extract_jar_blocks(jar_path: Path) -> dict[str, set[str]]:
    """Return {block_name: set_of_property_names} for every blockstate in the JAR."""
    blocks: dict[str, set[str]] = {}
    prefix = "assets/minecraft/blockstates/"
    with zipfile.ZipFile(jar_path) as zf:
        for name in zf.namelist():
            if not (name.startswith(prefix) and name.endswith(".json")):
                continue
            bid = name[len(prefix):-5]
            props: set[str] = set()
            try:
                data = json.loads(zf.read(name))
                if "variants" in data:
                    for key in data["variants"]:
                        if key:
                            for part in key.split(","):
                                if "=" in part:
                                    props.add(part.split("=", 1)[0])
                if "multipart" in data:
                    for clause in data["multipart"]:
                        when = clause.get("when", {})
                        for k in when:
                            if k not in ("OR", "AND"):
                                props.add(k)
                            else:
                                for sub in when[k]:
                                    props.update(sub.keys())
            except Exception:
                pass
            blocks[bid] = props
    return dict(sorted(blocks.items()))


def parse_block_properties(path: Path) -> tuple[dict[str, list[tuple[int, str]]], list[tuple[str, int, int]]]:
    """Return (block_name -> [(id, full_token)], duplicates)."""
    macros: dict[str, str] = {}
    mapping: dict[str, list[tuple[int, str]]] = defaultdict(list)
    seen_exact: dict[str, int] = {}
    duplicates: list[tuple[str, int, int]] = []

    in_113 = True
    in_else = False
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") and not line.startswith("#if") and not line.startswith("#define") and not line.startswith("#else") and not line.startswith("#endif"):
            continue
        if line.startswith("#if MC_VERSION >= 12105"):
            in_else = False
            continue
        if line.startswith("#else"):
            in_else = True
            continue
        if line.startswith("#endif"):
            in_else = False
            continue
        if in_else:
            continue
        if line.startswith("#define "):
            parts = line.split(None, 2)
            if len(parts) == 3:
                macros[parts[1]] = parts[2]
            continue
        m = re.match(r"^block\.(\d+)\s*=\s*(.+)$", line)
        if not m:
            continue
        bid = int(m.group(1))
        rhs = m.group(2)
        for k, v in macros.items():
            rhs = re.sub(rf"\b{re.escape(k)}\b", v, rhs)
        for tok in rhs.split():
            if tok.startswith("%") or tok.startswith("tags_"):
                continue
            if ":" in tok and not tok.startswith("minecraft:"):
                # Could be mod:block or block:prop=val
                head, rest = tok.split(":", 1)
                if "=" not in rest:
                    # modded block
                    continue
                base = head
            else:
                clean = tok[len("minecraft:"):] if tok.startswith("minecraft:") else tok
                base = clean.split(":", 1)[0]
            norm_tok = tok[len("minecraft:"):] if tok.startswith("minecraft:") else tok
            if norm_tok in seen_exact:
                duplicates.append((norm_tok, seen_exact[norm_tok], bid))
            else:
                seen_exact[norm_tok] = bid
            mapping[base].append((bid, norm_tok))
    return mapping, duplicates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jar", type=Path, default=None)
    ap.add_argument("--dump", type=Path, default=None, help="Dump full block list to file")
    args = ap.parse_args()

    jar = args.jar or find_latest_mc_jar()
    jar_blocks = extract_jar_blocks(jar)
    mapping, duplicates = parse_block_properties(BLOCK_PROPS)

    print(f"JAR: {jar} ({len(jar_blocks)} vanilla blockstates)")
    print(f"Duplicates in block.properties: {len(duplicates)}")
    for tok, first_id, dup_id in duplicates[:20]:
        print(f"  DUP {tok}: {first_id} vs {dup_id}")

    unmapped = [b for b in jar_blocks if b not in mapping]
    print(f"Unmapped vanilla blocks: {len(unmapped)}")

    cats: dict[str, list[str]] = defaultdict(list)
    for b in unmapped:
        props = jar_blocks[b]
        if b.endswith("_stairs"):
            cats["stairs"].append(b)
        elif b.endswith("_slab"):
            cats["slabs"].append(b)
        elif b.endswith("_wall"):
            cats["walls"].append(b)
        elif b.endswith("_button") or b.endswith("_pressure_plate"):
            cats["buttons_plates"].append(b)
        elif b.endswith("_banner") or b.endswith("_head") or b.endswith("_skull"):
            cats["banners_heads"].append(b)
        elif b.endswith("_shulker_box") or b == "shulker_box":
            cats["shulker_boxes"].append(b)
        elif b.endswith("_coral_block") or b.endswith("_coral"):
            cats["coral"].append(b)
        elif b in ("air", "cave_air", "void_air", "barrier", "light", "structure_void", "moving_piston"):
            cats["invisible_technical"].append(b)
        elif "rail" in b:
            cats["rails"].append(b)
        else:
            cats["other"].append(b)

    for cat in sorted(cats):
        print(f"\n[{cat}] ({len(cats[cat])}):")
        print("  " + ", ".join(cats[cat]))

    # Also detect blocks that are ONLY mapped with state qualifiers (e.g. lit=true only)
    partial_only = []
    for b in sorted(jar_blocks):
        if b not in mapping:
            continue
        entries = mapping[b]
        if all(":" in tok for _, tok in entries):
            states = sorted({tok.split(":", 1)[1] for _, tok in entries})
            # Skip stairs & slabs that cover all 3 types or all stair shapes
            if b.endswith("_stairs") and len(states) >= 24:
                continue
            if b.endswith("_slab") and {"type=bottom", "type=top", "type=double"}.issubset(set(states)):
                continue
            partial_only.append((b, states, sorted(jar_blocks[b])))
    print(f"\n[partial_state_only] ({len(partial_only)}):")
    for b, states, props in partial_only:
        print(f"  {b}: mapped={states}  (jar_props={props})")

    if args.dump:
        args.dump.write_text("\n".join(jar_blocks.keys()) + "\n")
        print(f"\nWrote {len(jar_blocks)} blocks to {args.dump}")


if __name__ == "__main__":
    main()
