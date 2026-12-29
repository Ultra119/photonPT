/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/c14_c18_bloom_upsample.fsh
  Progressively upsample bloom tiles
  You must define BLOOM_TILE_INDEX before including this file

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

#define bloom_tile_scale(i) 0.5 * exp2(-(i))
#define bloom_tile_offset(i) \
    vec2(1.0 - exp2(-(i)), float((i) & 1) * (1.0 - 0.5 * exp2(-(i))))

layout(location = 0) out vec3 bloom_tile;

/* RENDERTARGETS: 0 */

in vec2 uv;

uniform vec2 view_pixel_size;

const float tile_scale = bloom_tile_scale(BLOOM_TILE_INDEX);
const vec2 tile_offset = bloom_tile_offset(BLOOM_TILE_INDEX);

const float src_tile_scale = bloom_tile_scale(BLOOM_TILE_INDEX + 1);
const vec2 src_tile_offset = bloom_tile_offset(BLOOM_TILE_INDEX + 1);

uniform sampler2D colortex0;
#define SRC_SAMPLER colortex0

#include "/include/utility/bicubic.glsl"

void main() {
    ivec2 texel = ivec2(gl_FragCoord.xy);

#if BLOOM_TILE_INDEX == 4
    vec2 tile_uv = (uv - tile_offset) * rcp(tile_scale);
    if (all(greaterThanEqual(tile_uv, vec2(0.0)))
        && all(lessThanEqual(tile_uv, vec2(1.0)))) {
        vec2 pad_amount = 3.0 * view_pixel_size * rcp(tile_scale);
        vec2 uv_src = clamp(tile_uv, pad_amount, 1.0 - pad_amount) * src_tile_scale
            + src_tile_offset;

        // Physically shaped per-octave optical veil decay: tighter crisp core
        // around bright emitters with a restrained wide atmospheric halo.
        float octave_t = float(BLOOM_TILE_INDEX) * 0.25;
        float src_weight = mix(0.24, 0.80, 0.5 * BLOOM_SPREAD) * mix(1.06, 0.78, octave_t);
        src_weight = clamp(src_weight, 0.15, 0.88);
        bloom_tile = texelFetch(SRC_SAMPLER, texel, 0).rgb * (1.0 - src_weight); // Destination tile.
        bloom_tile += BLOOM_UPSAMPLING_FILTER(SRC_SAMPLER, uv_src).rgb * src_weight; // Source tile.
    } else {
        vec2 margin = 2.0 * view_pixel_size;
        bool in_tile_1 = uv.x <= 0.75 + margin.x && uv.y >= 0.75 - margin.y;
        bool in_tile_3 = uv.x >= 0.875 - margin.x && uv.x <= 0.9375 + margin.x
            && uv.y >= 0.9375 - margin.y;
        if (in_tile_1 || in_tile_3) {
            bloom_tile = texelFetch(SRC_SAMPLER, texel, 0).rgb;
        } else {
            discard;
        }
    }
#else
    vec2 pad_amount = 3.0 * view_pixel_size * rcp(tile_scale);
    vec2 uv_src = clamp(uv, pad_amount, 1.0 - pad_amount) * src_tile_scale
        + src_tile_offset;

    float octave_t = float(BLOOM_TILE_INDEX) * 0.25;
    float src_weight = mix(0.24, 0.80, 0.5 * BLOOM_SPREAD) * mix(1.06, 0.78, octave_t);
    src_weight = clamp(src_weight, 0.15, 0.88);
    bloom_tile = texelFetch(SRC_SAMPLER, texel, 0).rgb * (1.0 - src_weight); // Destination tile.
    bloom_tile += BLOOM_UPSAMPLING_FILTER(SRC_SAMPLER, uv_src).rgb * src_weight; // Source tile.
#endif
}

