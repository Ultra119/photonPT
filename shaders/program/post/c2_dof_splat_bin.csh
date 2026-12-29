/*
--------------------------------------------------------------------------------

  Photon Shader — Hybrid Highlight Bokeh Splatting (Pass C / composite2_c)

  Vulkan Movie mode only:
  Bins extracted HDR highlight bokeh sprites (from composite2_a) into 16x16
  full-resolution tile lists inside bufferObject.11 (up to 64 sprites per tile).
  Fixed dispatch of 256 x 64 = 16,384 threads covers BOKEH_MAX_SPRITES cleanly
  with immediate early-out for unused threads.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(256, 1, 1);

uniform sampler2D colortex0;
uniform float aspectRatio;

#include "/include/post_processing/camera_state.glsl"
#include "/include/post_processing/dof_common.glsl"
#define BOKEH_SPLAT_RW
#include "/include/post_processing/bokeh_splat_common.glsl"

void main() {
    uint idx = gl_GlobalInvocationID.x;
    uint total = min(bokeh_splat.sprite_count, BOKEH_MAX_SPRITES);

    ivec2 full_res = textureSize(colortex0, 0);
    ivec2 act_res = max(ivec2(round(vec2(full_res) * taau_render_scale)), ivec2(2));
    int tiles_x = clamp((act_res.x + 15) >> 4, 1, BOKEH_MAX_TILES_X);
    int tiles_y = clamp((act_res.y + 15) >> 4, 1, BOKEH_MAX_TILES_Y);

    if (idx == 0u) {
        bokeh_splat.tiles_x = uint(tiles_x);
        bokeh_splat.tiles_y = uint(tiles_y);
    }

    if (idx >= total) {
        return;
    }

    vec4 pos_coc_z = bokeh_splat.sprite_pos_coc_z[idx];
    vec2 s_uv = pos_coc_z.xy;
    float abs_coc = abs(pos_coc_z.z);
    if (abs_coc <= 1e-5) {
        return;
    }

    // Conservative screen-space bounding box accounting for polygonal corners,
    // Petzval swirly tangential elongation (up to ~1.26x), and comatic wings.
    float f_stop = clamp(camera_state.f_stop, 1.0, 22.0);
    float wide_open = 1.0 - smoothstep(1.4, 5.6, f_stop);
    float swirl_pad = 1.0 + 0.30 * clamp01(camera_state.eff_swirly_bokeh) * wide_open;
    float coma_pad = 1.0 + 0.25 * clamp01(camera_state.eff_coma) * wide_open;
    float pad = 1.18 * swirl_pad * coma_pad;

    float r_y_px = abs_coc * float(act_res.y) * pad;
    float r_x_px = (abs_coc / max(aspectRatio, 0.25)) * float(act_res.x) * pad;

    vec2 center_px = s_uv * vec2(act_res);
    int tmin_x = clamp(int(floor((center_px.x - r_x_px) * (1.0 / 16.0))), 0, tiles_x - 1);
    int tmax_x = clamp(int(floor((center_px.x + r_x_px) * (1.0 / 16.0))), 0, tiles_x - 1);
    int tmin_y = clamp(int(floor((center_px.y - r_y_px) * (1.0 / 16.0))), 0, tiles_y - 1);
    int tmax_y = clamp(int(floor((center_px.y + r_y_px) * (1.0 / 16.0))), 0, tiles_y - 1);

    for (int ty = tmin_y; ty <= tmax_y; ++ty) {
        int row = ty * tiles_x;
        for (int tx = tmin_x; tx <= tmax_x; ++tx) {
            int tile_idx = row + tx;
            if (tile_idx >= BOKEH_MAX_TILES) {
                continue;
            }
            uint slot = atomicAdd(bokeh_splat.tile_counts[tile_idx], 1u);
            if (slot < BOKEH_TILE_CAP) {
                bokeh_splat.tile_sprites[uint(tile_idx) * BOKEH_TILE_CAP + slot] = idx;
            }
        }
    }
}
