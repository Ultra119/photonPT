/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge (Upgraded unrolled Vulkan-safe separable blur)

  program/c13_bloom_gaussian_1.fsh
  1D vertical gaussian blur pass for bloom tiles

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

#define bloom_tile_scale(i) 0.5 * exp2(-(i))
#define bloom_tile_offset(i) \
    vec2(1.0 - exp2(-(i)), float((i) & 1) * (1.0 - 0.5 * exp2(-(i))))

layout(location = 0) out vec3 bloom_tiles;

/* RENDERTARGETS: 0 */

in vec2 uv;

uniform sampler2D colortex0;
uniform vec2 view_res;

void accum_v_tap(
    ivec2 texel,
    int dy,
    float w,
    int ymin,
    int ymax,
    inout vec3 sum,
    inout float wsum
) {
    ivec2 pos = texel + ivec2(0, dy);
    float mask = float(clamp(pos.y, ymin, ymax) == pos.y);
    float wm = w * mask;
    sum += texelFetch(colortex0, pos, 0).rgb * wm;
    wsum += wm;
}

void main() {
    ivec2 texel = ivec2(gl_FragCoord.xy);

    float a = -log2(1.0 - uv.x);
    int tile_index = int(a);

    float tile_scale = bloom_tile_scale(tile_index);
    vec2 tile_offset = bloom_tile_offset(tile_index);

    ivec2 bounds_min = ivec2(view_res * tile_offset);
    ivec2 bounds_max = ivec2(view_res * (tile_offset + tile_scale));

    if (clamp(texel.y, bounds_min.y, bounds_max.y) != texel.y
        || tile_index > 5) {
        int closest_tile = (uv.y < 0.66)
            ? int(0.5 * a + 0.25) * 2
            : int(0.5 * a - 0.25) * 2 + 1;

        float closest_scale = bloom_tile_scale(closest_tile);
        vec2 closest_offset = bloom_tile_offset(closest_tile);
        ivec2 closest_bounds_min = ivec2(view_res * closest_offset + 1);
        ivec2 closest_bounds_max
            = ivec2(view_res * (closest_offset + closest_scale) - 1);

        bloom_tiles = texelFetch(
            colortex0,
            clamp(texel, closest_bounds_min, closest_bounds_max),
            0
        ).rgb;
        return;
    }

    int ymin = bounds_min.y + 2;
    int ymax = bounds_max.y - 2;
    vec3 sum = vec3(0.0);
    float wsum = 0.0;

    // Unrolled 9-tap binomial Gaussian (zero dynamically indexed const arrays)
    accum_v_tap(texel, -4, 0.00390625, ymin, ymax, sum, wsum);
    accum_v_tap(texel, -3, 0.03125,    ymin, ymax, sum, wsum);
    accum_v_tap(texel, -2, 0.109375,   ymin, ymax, sum, wsum);
    accum_v_tap(texel, -1, 0.21875,    ymin, ymax, sum, wsum);
    accum_v_tap(texel,  0, 0.2734375,  ymin, ymax, sum, wsum);
    accum_v_tap(texel,  1, 0.21875,    ymin, ymax, sum, wsum);
    accum_v_tap(texel,  2, 0.109375,   ymin, ymax, sum, wsum);
    accum_v_tap(texel,  3, 0.03125,    ymin, ymax, sum, wsum);
    accum_v_tap(texel,  4, 0.00390625, ymin, ymax, sum, wsum);

    bloom_tiles = sum * rcp(max(wsum, eps));
}
