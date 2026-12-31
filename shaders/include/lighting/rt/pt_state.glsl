#ifndef INCLUDE_LIGHTING_RT_PT_STATE
#define INCLUDE_LIGHTING_RT_PT_STATE

// rtgi_frame_state_img has one row per parity. Column 0 contains the frame
// ID, layout tag and exact XY raster jitter in pixels. Columns 1 and 2
// contain the allocated and active size of the full and GI lattices.
const uint rtgi_frame_tag = 2u
#ifdef RTGI_EMITTER_SAMPLING
    | 4u
#ifdef RTGI_RESTIR_DI
    | 8u
#endif
#endif
#ifdef RTGI_RESTIR_GI
    | 16u
#endif
#ifdef RTGI_WORLD_CACHE
    | 32u
#endif
    | 64u
;
const uint rtgi_frame_counter_period = 720720u; // Iris SystemTimeUniforms

bool rtgi_previous_frame(uint previous, uint current) {
    return previous + 1u == current
        || (current == 0u && previous == rtgi_frame_counter_period - 1u);
}

// Each FP32 history bank stores slow RGB mean and metric first hit (mean.rgba),
// plus slow centered luminance dispersion, sum of squared temporal weights,
// supported frame age, and Winsorized fast EMA luminance (stats.xyzw) for
// ReBLUR-style Dual-History temporal adaptation.
float rtgi_mean_variance(vec4 stats) {
    return stats.y < 1.0 ? stats.x * stats.y / max(1.0 - stats.y, 1e-5) : 0.0;
}

// Reset debug image R. G is accepted footprint mass, B is fresh raw
// observation validity and A is the current observation's final blend.
const float rtgi_reset_none = 0.0;
const float rtgi_reset_sky = 1.0;
const float rtgi_reset_offscreen = 2.0;
const float rtgi_reset_geometry = 3.0;
const float rtgi_reset_hand = 5.0;
const float rtgi_reset_coverage = 6.0;
const float rtgi_reset_invalid = 7.0;
const float rtgi_reset_first = 8.0;
const float rtgi_reset_adaptive = 9.0;

// Compact 4-slot coplanar emitter list + smooth 5+ cluster avg_restir_y packed
// into a single uvec4 (bufferObject.3 dead bank `1 - bank`, 0 extra VRAM):
//   bits [0..27] of xyzw : 28-bit emitter cell keys
//   bit  31      of xyzw : slot valid bit
//   bit  28      of x    : many_emitters flag (5+ unique coplanar emitters)
//   11 bits (x[29..30], y[28..30], z[28..30], w[28..30]): log2 avg_restir_y
uvec4 bl_pack_4slot_di(uvec4 keys, bool many, float avg_y) {
    uint qy = (avg_y > 1e-4)
        ? uint(clamp(round((log2(avg_y) + 13.287712) * 68.0), 1.0, 2047.0))
        : 0u;
    uvec4 clean = keys & uvec4(0x8FFFFFFFu);
    clean.x |= (many ? (1u << 28u) : 0u) | ((qy & 3u) << 29u);
    clean.y |= ((qy >> 2u) & 7u) << 28u;
    clean.z |= ((qy >> 5u) & 7u) << 28u;
    clean.w |= ((qy >> 8u) & 7u) << 28u;
    return clean;
}

void bl_unpack_4slot_di(uvec4 packed, out uvec4 keys, out bool many, out float avg_y) {
    keys = packed & uvec4(0x8FFFFFFFu);
    many = ((packed.x >> 28u) & 1u) != 0u;
    uint qy = ((packed.x >> 29u) & 3u)
        | (((packed.y >> 28u) & 7u) << 2u)
        | (((packed.z >> 28u) & 7u) << 5u)
        | (((packed.w >> 28u) & 7u) << 8u);
    avg_y = (qy > 0u) ? exp2(float(qy) * (1.0 / 68.0) - 13.287712) : 0.0;
}

#endif
