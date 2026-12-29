#if !defined INCLUDE_POST_PROCESSING_BOKEH_SPLAT_COMMON
#define INCLUDE_POST_PROCESSING_BOKEH_SPLAT_COMMON

// Full-Resolution Tile-Binned Hybrid Highlight Bokeh Splatting (Vulkan Movie)
//
// bufferObject.11 = 10,108,992 bytes:
//   - 64 B header (sprite_count, tiles_x, tiles_y, padding)
//   - 16,384 extracted bright highlight sprites (2 x vec4 = 32 B each)
//   - 36,864 tile counts (up to 4096 x 2304 @ 16x16 tiles)
//   - 36,864 x 64 per-tile sprite index lists
//
// Lifecycle per frame (zero extra clear passes, zero race conditions):
//   1. composite2_a (c2_dof_presort)   : extracts isolated HDR highlights, subtracts
//                                        exact excess flux from gather input, appends
//                                        sprites via atomicAdd(sprite_count, 1u)
//   2. composite2_c (c2_dof_splat_bin) : bins sprites into overlapped 16x16 full-res tiles
//   3. composite2_d (c2_dof_splat_eval): evaluates analytic polygonal + soap-bubble +
//                                        swirly + cat's-eye + LoCA + comatic bokeh into
//                                        colorimg7, then resets tile_counts[tile] & sprite_count!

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
