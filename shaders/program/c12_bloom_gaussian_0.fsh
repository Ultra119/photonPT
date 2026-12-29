/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge (Upgraded unrolled Vulkan-safe separable blur)

  program/c12_bloom_gaussian_0.fsh
  1D horizontal gaussian blur pass for bloom tiles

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

void accum_h_tap(
    ivec2 texel,
    int dx,
    float w,
    int xmin,
    int xmax,
    inout vec3 sum,
    inout float wsum
) {
    ivec2 pos = texel + ivec2(dx, 0);
    float mask = float(clamp(pos.x, xmin, xmax) == pos.x);
    float wm = w * mask;
    sum += texelFetch(colortex0, pos, 0).rgb * wm;
    wsum += wm;
}

void main() {
    ivec2 texel = ivec2(gl_FragCoord.xy);

    int tile_index = int(-log2(1.0 - uv.x));
    float tile_scale = bloom_tile_scale(tile_index);
    vec2 tile_offset = bloom_tile_offset(tile_index);

    ivec2 bounds_min = ivec2(view_res * tile_offset);
    ivec2 bounds_max = ivec2(view_res * (tile_offset + tile_scale));

    if (clamp(texel.y, bounds_min.y, bounds_max.y) != texel.y
        || tile_index > 5) {
        discard;
        return;
    }

    int xmin = bounds_min.x + 2;
    int xmax = bounds_max.x - 2;
    vec3 sum = vec3(0.0);
    float wsum = 0.0;

    // Unrolled 9-tap binomial Gaussian (zero dynamically indexed const arrays)
    accum_h_tap(texel, -4, 0.00390625, xmin, xmax, sum, wsum);
    accum_h_tap(texel, -3, 0.03125,    xmin, xmax, sum, wsum);
    accum_h_tap(texel, -2, 0.109375,   xmin, xmax, sum, wsum);
    accum_h_tap(texel, -1, 0.21875,    xmin, xmax, sum, wsum);
    accum_h_tap(texel,  0, 0.2734375,  xmin, xmax, sum, wsum);
    accum_h_tap(texel,  1, 0.21875,    xmin, xmax, sum, wsum);
    accum_h_tap(texel,  2, 0.109375,   xmin, xmax, sum, wsum);
    accum_h_tap(texel,  3, 0.03125,    xmin, xmax, sum, wsum);
    accum_h_tap(texel,  4, 0.00390625, xmin, xmax, sum, wsum);

    bloom_tiles = sum * rcp(max(wsum, eps));
}
