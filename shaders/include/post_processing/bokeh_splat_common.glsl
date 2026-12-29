#if !defined INCLUDE_POST_PROCESSING_BOKEH_SPLAT_COMMON
#define INCLUDE_POST_PROCESSING_BOKEH_SPLAT_COMMON

// Full-res tile-binned highlight bokeh splatting in bufferObject.11 (10.1 MiB):
//   64 B header, 16384 sprites (32 B each), 36864 tile counts and 64-entry index lists.
//   composite2_a extracts highlights and subtracts excess flux from gather input;
//   composite2_c bins into 16x16 tiles; composite2_d splats to colorimg7 and resets counts.

const uint BOKEH_MAX_SPRITES = 16384u;
const int  BOKEH_MAX_TILES_X = 256;
const int  BOKEH_MAX_TILES_Y = 144;
const int  BOKEH_MAX_TILES   = 36864;
const uint BOKEH_TILE_CAP    = 64u;

#ifdef BOKEH_SPLAT_RW
layout(std430, binding = 11) buffer BokehSplatBuffer {
#else
layout(std430, binding = 11) readonly buffer BokehSplatBuffer {
#endif
    uint sprite_count;
    uint tiles_x;
    uint tiles_y;
    uint pad_u[13];

    // (uv.x, uv.y, signed_coc_uv, depth_m)
    vec4 sprite_pos_coc_z[BOKEH_MAX_SPRITES];
    // (excess_r, excess_g, excess_b, luma_ev)
    vec4 sprite_rgb_meta[BOKEH_MAX_SPRITES];

    uint tile_counts[BOKEH_MAX_TILES];
    uint tile_sprites[BOKEH_MAX_TILES * int(BOKEH_TILE_CAP)];
} bokeh_splat;

#endif // INCLUDE_POST_PROCESSING_BOKEH_SPLAT_COMMON
