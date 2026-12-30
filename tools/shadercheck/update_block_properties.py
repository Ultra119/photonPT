#!/usr/bin/env python3
"""Update shaders/block.properties with decoupled (shape_code << 8) | material_id
entries for stairs, slabs, walls, and all Minecraft 26.4.1 vanilla blocks.

Shape encoding (high byte of mc_Entity.x - 10000):
  0       : default full-cube / auto-AABB (10001..10255)
  1..4    : bottom straight stairs (N, E, S, W)
  5..8    : top straight stairs (N, E, S, W)
  9..16   : bottom corner stairs (outer NW/NE/SW/SE, inner missing SE/SW/NE/NW)
  17..24  : top corner stairs
  25      : bottom slab
  26      : top slab
  27      : partial non-cube auto-AABB override (walls, fences, carpets, etc.)
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from audit_blocks import extract_jar_blocks, find_latest_mc_jar, parse_block_properties

ROOT = Path(__file__).resolve().parents[2]
BLOCK_PROPS = ROOT / "shaders" / "block.properties"

STAIR_SHAPES: list[tuple[int, list[str]]] = [
    (1, ["half=bottom:facing=north:shape=straight"]),
    (2, ["half=bottom:facing=east:shape=straight"]),
    (3, ["half=bottom:facing=south:shape=straight"]),
    (4, ["half=bottom:facing=west:shape=straight"]),
    (5, ["half=top:facing=north:shape=straight"]),
    (6, ["half=top:facing=east:shape=straight"]),
    (7, ["half=top:facing=south:shape=straight"]),
    (8, ["half=top:facing=west:shape=straight"]),
    (9,  ["half=bottom:facing=north:shape=outer_left",  "half=bottom:facing=west:shape=outer_right"]),
    (10, ["half=bottom:facing=north:shape=outer_right", "half=bottom:facing=east:shape=outer_left"]),
    (11, ["half=bottom:facing=south:shape=outer_right", "half=bottom:facing=west:shape=outer_left"]),
    (12, ["half=bottom:facing=south:shape=outer_left",  "half=bottom:facing=east:shape=outer_right"]),
    (13, ["half=bottom:facing=north:shape=inner_left",  "half=bottom:facing=west:shape=inner_right"]),
    (14, ["half=bottom:facing=north:shape=inner_right", "half=bottom:facing=east:shape=inner_left"]),
    (15, ["half=bottom:facing=south:shape=inner_right", "half=bottom:facing=west:shape=inner_left"]),
    (16, ["half=bottom:facing=south:shape=inner_left",  "half=bottom:facing=east:shape=inner_right"]),
    (17, ["half=top:facing=north:shape=outer_left",     "half=top:facing=west:shape=outer_right"]),
    (18, ["half=top:facing=north:shape=outer_right",    "half=top:facing=east:shape=outer_left"]),
    (19, ["half=top:facing=south:shape=outer_right",    "half=top:facing=west:shape=outer_left"]),
    (20, ["half=top:facing=south:shape=outer_left",     "half=top:facing=east:shape=outer_right"]),
    (21, ["half=top:facing=north:shape=inner_left",     "half=top:facing=west:shape=inner_right"]),
    (22, ["half=top:facing=north:shape=inner_right",    "half=top:facing=east:shape=inner_left"]),
    (23, ["half=top:facing=south:shape=inner_right",    "half=top:facing=west:shape=inner_left"]),
    (24, ["half=top:facing=south:shape=inner_left",     "half=top:facing=east:shape=inner_right"]),
]

WOOD_PREFIXES = (
    "oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove",
    "cherry", "pale_oak", "bamboo", "bamboo_mosaic", "crimson", "warped",
    "poplar", "petrified_oak",
)

COLORS = (
    "white", "orange", "magenta", "light_blue", "yellow", "lime", "pink",
    "gray", "light_gray", "cyan", "purple", "blue", "brown", "green", "red",
    "black",
)


def classify_architectural_material(block: str) -> int:
    """Return canonical material_id (0..255) for any stair, slab, or wall."""
    base = re.sub(r"_(stairs|slab|wall)$", "", block)

    if base in ("sandstone", "cut_sandstone", "smooth_sandstone"):
        return 7
    if base in ("red_sandstone", "cut_red_sandstone", "smooth_red_sandstone"):
        return 9
    if base in ("packed_ice_brick",):
        return 8
    if base in ("granite", "diorite"):
        return 10
    if "copper" in base:
        return 27
    if base in WOOD_PREFIXES:
        return 29
    if base.endswith("_wool"):
        return 97
    if base in ("quartz", "smooth_quartz", "purpur", "calcite", "polished_calcite"):
        return 145
    if base in (
        "polished_granite", "polished_diorite", "polished_andesite",
        "polished_deepslate", "polished_blackstone", "polished_tuff",
        "polished_cinnabar", "polished_sulfur", "smooth_stone",
    ):
        return 146
    if base in ("prismarine", "prismarine_brick", "dark_prismarine"):
        return 147
    if base in (
        "brick", "stone_brick", "mossy_stone_brick", "deepslate_brick",
        "deepslate_tile", "polished_blackstone_brick", "tuff_brick",
        "nether_brick", "red_nether_brick", "end_stone_brick", "mud_brick",
        "resin_brick", "polished_calcite_brick", "cinnabar_brick",
        "sulfur_brick",
    ):
        return 148
    if base.endswith("_concrete"):
        return 149
    if base in (
        "stone", "cobblestone", "mossy_cobblestone", "cobbled_deepslate",
        "andesite", "tuff", "blackstone", "cinnabar", "sulfur",
    ):
        return 152
    if base in ("snow_brick",):
        return 153
    raise ValueError(f"Unclassified architectural block: {block} (base={base})")


def append_unique_tokens(line: str, extra: list[str]) -> str:
    m = re.match(r"^(block\.\d+\s*=\s*)(.*)$", line)
    assert m, f"Unexpected line: {line}"
    prefix, body = m.group(1), m.group(2)
    existing = body.split()
    seen = set(existing)
    for tok in extra:
        if tok not in seen:
            existing.append(tok)
            seen.add(tok)
    return prefix + " ".join(existing)


def remove_tokens(line: str, drop: set[str]) -> str:
    m = re.match(r"^(block\.\d+\s*=\s*)(.*)$", line)
    assert m
    prefix, body = m.group(1), m.group(2)
    kept = [t for t in body.split() if t not in drop]
    return prefix + " ".join(kept)


def main() -> None:
    jar = find_latest_mc_jar()
    jar_blocks = extract_jar_blocks(jar)

    all_stairs = sorted(b for b in jar_blocks if b.endswith("_stairs"))
    all_slabs = sorted(b for b in jar_blocks if b.endswith("_slab"))
    all_walls = sorted(b for b in jar_blocks if b.endswith("_wall"))

    # Group stairs/slabs/walls by material_id
    stairs_by_mat: dict[int, list[str]] = defaultdict(list)
    for s in all_stairs:
        stairs_by_mat[classify_architectural_material(s)].append(s)

    slabs_by_mat: dict[int, list[str]] = defaultdict(list)
    for s in all_slabs:
        slabs_by_mat[classify_architectural_material(s)].append(s)

    walls_by_mat: dict[int, list[str]] = defaultdict(list)
    for w in all_walls:
        walls_by_mat[classify_architectural_material(w)].append(w)

    # Extra partial non-cube (shape_code=27) blocks mapped to real materials
    partial_by_mat: dict[int, list[str]] = defaultdict(list)
    for mat, ws in walls_by_mat.items():
        partial_by_mat[mat].extend(ws)

    # Fences, carpets, snow layers, beds, banners, pressure plates, shulker boxes,
    # decorated pot, conduit, ender chest, icicle, ice crystal, farmland, etc.
    partial_by_mat[8].extend(["icicle", "ice_crystal"])
    partial_by_mat[11].extend(["ender_chest"])
    partial_by_mat[13].extend(["conduit"])
    partial_by_mat[29].extend([
        "acacia_fence", "bamboo_fence", "birch_fence", "cherry_fence",
        "crimson_fence", "dark_oak_fence", "fence", "jungle_fence",
        "mangrove_fence", "oak_fence", "pale_oak_fence", "poplar_fence",
        "spruce_fence", "warped_fence",
        "acacia_pressure_plate", "bamboo_pressure_plate", "birch_pressure_plate",
        "cherry_pressure_plate", "crimson_pressure_plate", "dark_oak_pressure_plate",
        "jungle_pressure_plate", "mangrove_pressure_plate", "oak_pressure_plate",
        "pale_oak_pressure_plate", "poplar_pressure_plate", "spruce_pressure_plate",
        "warped_pressure_plate", "piston_head",
    ])
    partial_by_mat[97].extend(
        [f"{c}_carpet" for c in COLORS]
        + [f"{c}_bed" for c in COLORS] + ["straw_bed"]
        + [f"{c}_banner" for c in COLORS]
        + [f"{c}_wall_banner" for c in COLORS]
    )
    partial_by_mat[145].extend(["daylight_detector", "daylight_sensor"])
    partial_by_mat[146].extend(["polished_blackstone_pressure_plate"])
    partial_by_mat[147].extend(["end_portal_frame:eye=false"])
    partial_by_mat[148].extend(["nether_brick_fence"])
    partial_by_mat[149].extend(["shulker_box"] + [f"{c}_shulker_box" for c in COLORS])
    partial_by_mat[150].extend(["decorated_pot"])
    partial_by_mat[152].extend(["stone_pressure_plate"])
    partial_by_mat[153].extend(["snow"])
    partial_by_mat[155].extend(["moss_carpet", "farmland"])

    # Full-cube additions to existing material lines (including double slabs!)
    full_additions: dict[int, list[str]] = defaultdict(list)
    for mat, sls in slabs_by_mat.items():
        for s in sls:
            full_additions[mat].append(f"{s}:type=double")

    full_additions[10002 - 10000].extend(["golden_dandelion", "poplar_sapling"])
    full_additions[10005 - 10000].extend([
        "orange_poplar_leaves", "red_poplar_leaves", "yellow_poplar_leaves",
    ])
    full_additions[10007 - 10000].extend(["suspicious_sand"])
    full_additions[10008 - 10000].extend([
        "frosted_ice", "brittle_ice", "packed_ice_bricks", "chiseled_packed_ice",
    ])
    full_additions[10011 - 10000].extend(["respawn_anchor:charges=0"])
    full_additions[10018 - 10000].extend(["heavy_core", "vault"])
    full_additions[10029 - 10000].extend([
        "poplar_planks", "poplar_log", "poplar_wood",
        "stripped_poplar_log", "stripped_poplar_wood", "bee_nest",
    ])
    full_additions[10124 - 10000].extend([
        "respawn_anchor:charges=1", "respawn_anchor:charges=2",
        "respawn_anchor:charges=3", "respawn_anchor:charges=4",
    ])
    full_additions[10145 - 10000].extend([
        "calcite_pillar", "polished_calcite",
    ])
    full_additions[10146 - 10000].extend([
        "polished_cinnabar", "polished_sulfur", "chiseled_cinnabar",
        "chiseled_sulfur", "chiseled_soulshale", "redstone_lamp:lit=false",
        "command_block", "chain_command_block", "repeating_command_block",
        "structure_block", "jigsaw", "test_block", "test_instance_block",
    ])
    full_additions[10148 - 10000].extend([
        "polished_calcite_bricks", "cinnabar_bricks", "sulfur_bricks",
        "infested_stone_bricks", "infested_mossy_stone_bricks",
        "infested_cracked_stone_bricks", "infested_chiseled_stone_bricks",
        "furnace:lit=false", "blast_furnace:lit=false", "smoker:lit=false",
        "crafter", "dispenser", "dropper", "observer", "piston", "sticky_piston",
    ])
    full_additions[10149 - 10000].extend(["honeycomb_block"])
    full_additions[10152 - 10000].extend([
        "cinnabar", "sulfur", "potent_sulfur",
        "infested_stone", "infested_cobblestone", "infested_deepslate",
        "brain_coral_block", "bubble_coral_block", "fire_coral_block",
        "horn_coral_block", "tube_coral_block",
        "dead_brain_coral_block", "dead_bubble_coral_block",
        "dead_fire_coral_block", "dead_horn_coral_block",
        "dead_tube_coral_block",
    ])
    full_additions[10153 - 10000].extend(["snow_bricks"])
    full_additions[10155 - 10000].extend([
        "muddy_mangrove_roots", "suspicious_gravel", "dried_ghast",
        "target", "tnt",
    ])

    # Build the decoupled shape+material block section
    shape_lines: list[str] = [
        "# -------------------------------------------------------------------------",
        "#   Decoupled Shape + Material Classes: id = 10000 + (shape_code << 8) + mat",
        "#     shape_code  1..8  : straight stairs (bottom N/E/S/W, top N/E/S/W)",
        "#     shape_code  9..24 : corner stairs (bottom/top outer & inner quadrants)",
        "#     shape_code 25..26 : slabs (bottom, top)",
        "#     shape_code 27     : partial non-cube auto-AABB (walls, fences, carpets, etc.)",
        "#   Low 8 bits emit exact PBR material_mask to colortex1; high bits drive",
        "#   exact voxel geometry in voxel_update.glsl with 1-vertex/quad fast path.",
        "# -------------------------------------------------------------------------",
    ]
    for mat in sorted(stairs_by_mat):
        blocks = sorted(stairs_by_mat[mat])
        shape_lines.append(f"# Stairs (material {mat})")
        for sc, suffixes in STAIR_SHAPES:
            bid = 10000 + (sc << 8) + mat
            toks = [f"{b}:{suf}" for b in blocks for suf in suffixes]
            shape_lines.append(f"block.{bid} = " + " ".join(toks))

    shape_lines.append("")
    shape_lines.append("# Slabs (bottom = shape 25, top = shape 26; double slabs stay full-cube)")
    for mat in sorted(slabs_by_mat):
        blocks = sorted(slabs_by_mat[mat])
        bid_bot = 10000 + (25 << 8) + mat
        bid_top = 10000 + (26 << 8) + mat
        shape_lines.append(f"block.{bid_bot} = " + " ".join(f"{b}:type=bottom" for b in blocks))
        shape_lines.append(f"block.{bid_top} = " + " ".join(f"{b}:type=top" for b in blocks))

    shape_lines.append("")
    shape_lines.append("# Partial non-cube auto-AABB blocks (shape 27: walls, fences, carpets, beds, shulkers, etc.)")
    for mat in sorted(partial_by_mat):
        blocks = sorted(set(partial_by_mat[mat]))
        bid = 10000 + (27 << 8) + mat
        shape_lines.append(f"block.{bid} = " + " ".join(blocks))

    # Rewrite shaders/block.properties
    old_lines = BLOCK_PROPS.read_text().splitlines()
    new_lines: list[str] = []
    skip_old_shapes = False
    replaced_shapes = False
    old_shape_ids = (
        {10098, 10099, 10100, 10101, 10104, 10105, 10106, 10107, 10108, 10109, 10110, 10112, 10113}
        | set(range(10128, 10144))
    )

    for line in old_lines:
        stripped = line.strip()
        if stripped == "# Partial-block shape classes":
            skip_old_shapes = True
            if not replaced_shapes:
                new_lines.extend(shape_lines)
                replaced_shapes = True
            continue
        if skip_old_shapes:
            if stripped.startswith("# Non-solid, non-SSS thin/cross/structural decor"):
                skip_old_shapes = False
                new_lines.append("")
                new_lines.append(line)
            continue

        m = re.match(r"^block\.(\d+)\s*=", stripped)
        if m:
            bid = int(m.group(1))
            if bid in old_shape_ids:
                continue
            mat_id = bid - 10000
            if bid == 10009:
                line = remove_tokens(line, {"standstone_wall"})
            elif bid == 10010:
                line = remove_tokens(line, {"polished_granite_wall", "polished_diorite_wall"})
            if mat_id in full_additions:
                line = append_unique_tokens(line, full_additions[mat_id])
        new_lines.append(line)

    assert replaced_shapes, "Did not find '# Partial-block shape classes' anchor!"
    BLOCK_PROPS.write_text("\n".join(new_lines) + "\n")

    # Self-verify immediately
    mapping, duplicates = parse_block_properties(BLOCK_PROPS)
    print(f"Updated {BLOCK_PROPS} ({len(new_lines)} lines)")
    print(f"Duplicates: {len(duplicates)}")
    for tok, a, b in duplicates[:20]:
        print(f"  DUP {tok}: {a} vs {b}")
    if duplicates:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
