/*
--------------------------------------------------------------------------------

  Photon Shader — 3D Froxel Volumetric Fog (Pass A: Inject + Temporal)

  Populates local per-meter (scattering, extinction) for every froxel cell
  in Wave32 (4x4x2), checks voxel_img for wall-leakage & interior detection,
  adds subtle held-light volumetric haze, and temporally reprojects against
  the previous frame's local froxel bank.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 4, local_size_y = 4, local_size_z = 2) in;

#ifndef FROXEL_QUALITY
#define FROXEL_QUALITY 2
#endif

#if FROXEL_QUALITY == 0
const ivec3 workGroups = ivec3(24, 14, 24);
#elif FROXEL_QUALITY == 1
const ivec3 workGroups = ivec3(32, 18, 24);
#elif FROXEL_QUALITY == 3
const ivec3 workGroups = ivec3(60, 34, 48);
#else
const ivec3 workGroups = ivec3(40, 23, 32);
#endif

// ------------
//   Uniforms
// ------------

uniform sampler2D noisetex;
uniform sampler3D stbn_tex;

#if defined WORLD_END || defined WORLD_NETHER
uniform sampler3D colortex0; // 64^3 3D Worley noise (worley_swirley.dat)
#endif
uniform sampler2D colortex4; // sky map & light palette
#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
uniform sampler2D colortex8; // cloud shadow map
#endif

uniform usampler3D voxel_sampler;
uniform sampler2D depthtex1;

#ifndef WORLD_NETHER
uniform sampler2D shadowtex0;
uniform sampler2DShadow shadowtex1;
#if defined SHADOW_COLOR || defined BIOME_WATER_COLOR
uniform sampler2D shadowcolor0;
#endif
#endif

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;
uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;

uniform mat4 shadowModelView;
uniform mat4 shadowModelViewInverse;
uniform mat4 shadowProjection;
uniform mat4 shadowProjectionInverse;

#include "/include/utility/camera_motion.glsl"

uniform float near;
uniform float far;

uniform float blindness;
uniform float nightVision;
uniform float darknessFactor;
uniform float eyeAltitude;
uniform float rainStrength;
uniform float wetness;

uniform float sunAngle;
uniform float frameTimeCounter;

uniform int isEyeInWater;
uniform int worldTime;
uniform int worldDay;
uniform int moonPhase;
uniform int frameCounter;

uniform int heldBlockLightValue;
uniform int heldBlockLightValue2;
uniform int heldItemId;
uniform int heldItemId2;

uniform float world_age;

uniform vec3 light_dir;
uniform vec3 sun_dir;
uniform vec3 moon_dir;

uniform vec2 view_res;
uniform vec2 view_pixel_size;
uniform vec2 taa_offset;

uniform float eye_skylight;
uniform float desert_sandstorm;

uniform float biome_cave;
uniform float biome_temperate;
uniform float biome_arid;
uniform float biome_snowy;
uniform float biome_taiga;
uniform float biome_jungle;
uniform float biome_swamp;
uniform float biome_may_rain;
uniform float biome_may_snow;
uniform float biome_temperature;
uniform float biome_humidity;

uniform float time_sunrise;
uniform float time_noon;
uniform float time_sunset;
uniform float time_midnight;

// ------------
//   Includes
// ------------

#define FROXEL_FOG_SSBO_RW
#include "/include/fog/froxel_fog.glsl"
#include "/include/lighting/colors/blocklight_color.glsl"
#include "/include/lighting/shadows/distortion.glsl"
#include "/include/lighting/voxel/voxel_storage.glsl"
#ifdef RTGI_EMITTER_SAMPLING
#include "/include/lighting/voxel/emitter_index_layout.glsl"
#endif
#include "/include/sky/projection.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/phase_functions.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/space_conversion.glsl"

#ifdef RTGI_EMITTER_SAMPLING
layout(std430, binding = 4) readonly buffer RtgiEmitterIndexBuffer {
    uint rtgi_emitter_index_buf[];
};
#endif

#if defined WORLD_OVERWORLD
#include "/include/fog/overworld/constants.glsl"
#include "/include/fog/overworld/lighting.glsl"
#include "/include/fog/overworld/parameters.glsl"
#include "/include/sky/clouds/base.glsl"
#define CLOUD_D1_SETUP_SSBO
#include "/include/sky/clouds/scatter_clipmap.glsl"
#ifdef CLOUD_SHADOWS
#include "/include/lighting/cloud_shadows.glsl"
#endif
#endif

// Unpack held item emitter color from item.properties (10032..10079 -> voxel palette)
vec3 froxel_held_item_color(int item_id) {
    if (item_id >= 10032 && item_id <= 10079) {
        uint palette_id = emitter_palette_id(uint(item_id - 10000));
        return max0(get_voxel_light_color(palette_id) * rec709_to_rec2020);
    }
    return blocklight_color;
}

// Check if a voxel coordinate contains opaque solid terrain (ignoring air,
// emitters, glass/water, thin/plant shapes, and leaves so forests stay natural).
// Includes stairs so sloped village roofs block both sky mist and local lights.
bool froxel_is_opaque_terrain_voxel(ivec3 vc) {
    if (!is_inside_voxel_grid(vc)) {
        return false;
    }
    uint payload = texelFetch(voxel_sampler, vc, 0).r;
    if (payload == 0u || (payload >> 31u) != 0u) {
        return false;
    }
    bool is_translucent = ((payload >> 23u) & 1u) != 0u;
    uint shape = (payload >> 19u) & 0xFu;
    uint block_id = (payload >> 24u) & 0x7Fu;
    bool opaque_shape = (shape == VOXEL_SHAPE_CUBE)
        || (shape == VOXEL_SHAPE_SLAB_BOTTOM)
        || (shape == VOXEL_SHAPE_SLAB_TOP)
        || (shape == VOXEL_SHAPE_STAIRS_B_N)
        || (shape >= VOXEL_SHAPE_STAIRS_B_E);
    return !is_translucent && opaque_shape && block_id != 5u;
}

// Check if a scene-space point lies inside a solid opaque full-cube voxel.
// Prevents outdoor sunlit shafts and held-light glow from leaking across 1-block walls.
bool froxel_inside_solid_voxel(vec3 scene_pos) {
    return froxel_is_opaque_terrain_voxel(ivec3(floor(scene_to_voxel_space(scene_pos))));
}

// 3D voxel sky-hemisphere visibility per froxel (inside RT_CLIPMAP_SIZE).
// Detects both overhead roofs (cave tunnels / rooms) and surrounding pit walls
// (looking straight down into a dark cave hole from daylight). Handles froxels
// below the clipmap bottom (vc.y < 0) by probing the overhead terrain crust
// instead of falsely assuming open sky.
float froxel_voxel_sky_visibility(vec3 scene_pos, vec4 stbn, float opaque_shadow) {
    vec3 vpos = scene_to_voxel_space(scene_pos);
    ivec3 vc = ivec3(floor(vpos));
    if (vc.x < 0 || vc.x >= rt_voxel_size.x || vc.z < 0 || vc.z >= rt_voxel_size.z) {
        // Outside the horizontal voxel clipmap, keep open sky & valleys at 1.0,
        // and smoothly occlude only deep underground tunnels when camera is in a cave.
        float world_y = scene_pos.y + cameraPosition.y;
        return 1.0 - biome_cave * smoothstep(SEA_LEVEL - 4.0, SEA_LEVEL - 16.0, world_y);
    }
    if (vc.y >= rt_voxel_size.y) {
        return 1.0;
    }

    // If below the clipmap vertical span (> 64 blocks below camera), probe the
    // overhead crust inside the clipmap and damp heavily in shadow.
    if (vc.y < 0) {
        ivec3 base_c = ivec3(vc.x, 0, vc.z);
        float jz = stbn.w;
        bool crust = froxel_is_opaque_terrain_voxel(base_c + ivec3(0, int(2.0 + 6.0 * jz), 0))
            || froxel_is_opaque_terrain_voxel(base_c + ivec3(0, int(12.0 + 12.0 * jz), 0))
            || froxel_is_opaque_terrain_voxel(base_c + ivec3(0, int(28.0 + 18.0 * jz), 0))
            || froxel_is_opaque_terrain_voxel(base_c + ivec3(0, int(48.0 + 15.0 * jz), 0));
        if (crust) {
            return 0.0;
        }
        return mix(0.05, 0.35, opaque_shadow) * (1.0 - biome_cave);
    }

    // 1. Zenith roof probe: dense near-roof checks (1..5 blocks) catch 1-block and
    //    slab roofs on 100% of frames with zero flicker, plus stratified tall-cave taps up to +62.
    float zenith_open = 1.0;
    float jz = stbn.w;
    for (int dy = 1; dy <= 5 + int(frameCounter < -1); ++dy) {
        if (froxel_is_opaque_terrain_voxel(vc + ivec3(0, dy, 0))) {
            zenith_open = 0.0;
            break;
        }
    }
    if (zenith_open > 0.5
        && (froxel_is_opaque_terrain_voxel(vc + ivec3(0, int(6.0 + 2.0 * jz), 0))
            || froxel_is_opaque_terrain_voxel(vc + ivec3(0, int(8.5 + 3.5 * jz), 0))
            || froxel_is_opaque_terrain_voxel(vc + ivec3(0, int(13.0 + 6.0 * jz), 0))
            || froxel_is_opaque_terrain_voxel(vc + ivec3(0, int(21.0 + 9.0 * jz), 0))
            || froxel_is_opaque_terrain_voxel(vc + ivec3(0, int(33.0 + 12.0 * jz), 0))
            || froxel_is_opaque_terrain_voxel(vc + ivec3(0, int(48.0 + 14.0 * jz), 0)))) {
        zenith_open = 0.0;
    }

    // 2. Two opposite 45-deg sky-cone probes rotated by STBN azimuth (4 taps up to 34 blocks)
    float angle = stbn.x * pi;
    vec2 horiz = vec2(cos(angle), sin(angle));
    float side_a = 1.0;
    float side_b = 1.0;

    float r0 = 2.0 + 1.5 * stbn.y;
    float r1 = 6.0 + 3.5 * stbn.z;
    float r2 = 13.0 + 6.5 * stbn.w;
    float r3 = 23.0 + 11.0 * stbn.y;

    if (froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + vec3(horiz.x * r0, r0, horiz.y * r0))))
        || froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + vec3(horiz.x * r1, r1, horiz.y * r1))))
        || froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + vec3(horiz.x * r2, r2, horiz.y * r2))))
        || froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + vec3(horiz.x * r3, r3, horiz.y * r3))))) {
        side_a = 0.0;
    }
    if (froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + vec3(-horiz.x * r0, r0, -horiz.y * r0))))
        || froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + vec3(-horiz.x * r1, r1, -horiz.y * r1))))
        || froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + vec3(-horiz.x * r2, r2, -horiz.y * r2))))
        || froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + vec3(-horiz.x * r3, r3, -horiz.y * r3))))) {
        side_b = 0.0;
    }

    // Weight by hemisphere solid angle; cap tightly under solid overhead roofs so
    // tall caverns never receive bright daytime/sunset outdoor sky ambient mist.
    float vis = (zenith_open > 0.5)
        ? (0.12 + 0.44 * (side_a + side_b))
        : (0.18 * (side_a + side_b));
    return vis * vis;
}

#if defined WORLD_OVERWORLD
// Detect wide open water bodies (rivers >= ~12 blocks wide, lakes, oceans) at
// SEA_LEVEL while skipping small/shallow puddles and narrow dry ravines.
// Uses an 8-tap jittered horizontal ring (radius 6.5..9.5 blocks, checking
// depth >= 2 blocks at y = SEA_LEVEL - 1 & -2) in voxel_sampler, with seamless
// shadowcolor0 water-flag extension beyond the voxel clipmap.
float froxel_open_water_basin(vec3 scene_pos, vec4 stbn) {
    vec3 water_scene = vec3(
        scene_pos.x,
        (SEA_LEVEL - 1.0) - cameraPosition.y,
        scene_pos.z
    );
    vec3 wv = scene_to_voxel_space(water_scene);
    ivec3 wc = ivec3(floor(wv));

    bool in_voxel_ring = wc.x >= 10 && wc.x < rt_voxel_size.x - 10
        && wc.z >= 10 && wc.z < rt_voxel_size.z - 10
        && wc.y >= 1 && wc.y < rt_voxel_size.y - 1;

    if (in_voxel_ring) {
        // Must be open air above water and >= 2 blocks deep at center (skips land & 1-block puddles)
        if (froxel_is_opaque_terrain_voxel(wc)
            || froxel_is_opaque_terrain_voxel(wc + ivec3(0, -1, 0))
            || froxel_is_opaque_terrain_voxel(wc + ivec3(0, 1, 0))) {
            return 0.0;
        }

        // 8-tap rotated ring (r = 6.5..9.5 blocks -> 13..19 block diameter rejects small puddles)
        float base_ang = stbn.x * (0.25 * pi);
        float ring_r = mix(6.5, 9.5, stbn.y);
        float open_hits = 0.0;
        for (int i = 0; i < 8 + int(frameCounter < -1); ++i) {
            float a = base_ang + float(i) * (0.25 * pi);
            ivec3 off = ivec3(int(round(cos(a) * ring_r)), 0, int(round(sin(a) * ring_r)));
            ivec3 rc = wc + off;
            if (!froxel_is_opaque_terrain_voxel(rc)
                && !froxel_is_opaque_terrain_voxel(rc + ivec3(0, -1, 0))) {
                open_hits += 1.0;
            }
        }

        float basin = smoothstep(3.5, 7.2, open_hits);
        if (basin <= 0.001) {
            return 0.0;
        }

#if defined SHADOW_COLOR || defined BIOME_WATER_COLOR
        // Guard against wide empty air basins (e.g. Superflat worlds below SEA_LEVEL):
        // when the water plane is sunlit in the shadow map, confirm water flag (alpha > 0.5).
        vec3 wsp = distort_shadow_space(
            project_ortho(shadowProjection, transform(shadowModelView, water_scene))
        ) * 0.5 + 0.5;
        if (clamp01(wsp) == wsp) {
            float w_sun = texture(shadowtex1, wsp);
            if (w_sun > 0.65) {
                int shadow_res = int(float(shadowMapResolution) * MC_SHADOW_QUALITY);
                ivec2 wt = clamp(ivec2(wsp.xy * float(shadow_res)), ivec2(0), ivec2(shadow_res - 1));
                float w_flag = texelFetch(shadowcolor0, wt, 0).a;
                if (w_flag < 0.5) {
                    return 0.0;
                }
            }
        }
#endif
        return basin;
    }

#if defined SHADOW_COLOR || defined BIOME_WATER_COLOR
    // Beyond the voxel clipmap: 5-tap wide cross (radius 8 blocks) in shadowcolor0
    int shadow_res = int(float(shadowMapResolution) * MC_SHADOW_QUALITY);
    float hits = 0.0;
    for (int i = 0; i < 5 + int(frameCounter < -1); ++i) {
        float s = ((i & 1) != 0) ? 8.0 : -8.0;
        vec2 c_off = (i == 0) ? vec2(0.0) : ((i <= 2) ? vec2(s, 0.0) : vec2(0.0, s));
        vec3 p_s = water_scene + vec3(c_off.x, 0.0, c_off.y);
        vec3 sp = distort_shadow_space(
            project_ortho(shadowProjection, transform(shadowModelView, p_s))
        ) * 0.5 + 0.5;
        if (clamp01(sp.xy) == sp.xy) {
            ivec2 t = clamp(ivec2(sp.xy * float(shadow_res)), ivec2(0), ivec2(shadow_res - 1));
            if (texelFetch(shadowcolor0, t, 0).a > 0.5) {
                hits += 1.0;
            }
        }
    }
    return smoothstep(2.5, 4.8, hits);
#else
    return 0.0;
#endif
}
#endif

// Subtle volumetric haze around the player's held light source(s).
vec3 froxel_held_light_scattering(
    vec3 scene_pos,
    vec3 world_dir,
    float local_density_hint,
    bool inside_solid
) {
    int lv1 = heldBlockLightValue;
    int lv2 = heldBlockLightValue2;
    int max_lv = max(lv1, lv2);
    if (max_lv <= 0 || inside_solid) {
        return vec3(0.0);
    }

    vec3 eye_scene = gbufferModelViewInverse[3].xyz;
    vec3 delta = scene_pos - eye_scene;
    float dist_sq = dot(delta, delta);
    if (dist_sq > 196.0) { // > 14 m cutoff
        return vec3(0.0);
    }

    float dist = sqrt(max(dist_sq, 1e-4));
    vec3 light_col = (lv1 >= lv2)
        ? froxel_held_item_color(heldItemId)
        : froxel_held_item_color(heldItemId2);
    float intensity = clamp01(float(max_lv) / 15.0);

    // Smooth near-camera attenuation avoiding blinding flash at dist -> 0
    float near_fade = smoothstep(0.35, 1.4, dist);
    float falloff = near_fade * rcp(1.5 + 0.22 * dist_sq) * exp(-0.12 * dist);

    // Gentle midpoint solid check when dist > 2 blocks so held light does not
    // illuminate fog on the far side of an adjacent wall.
    if (dist > 1.8 && froxel_inside_solid_voxel(eye_scene + 0.5 * delta)) {
        return vec3(0.0);
    }

    // Slightly forward-biased isotropic dust scattering, light & tasteful
    float medium_factor = clamp(local_density_hint * 12.0 + 0.25, 0.25, 1.35);
    return light_col * (0.011 * intensity * intensity * falloff * medium_factor * isotropic_phase);
}

#ifdef RTGI_EMITTER_SAMPLING
const float FROXEL_EMIT_MAX_DIST = 14.0;
const float FROXEL_EMIT_MAX_DIST_SQ = FROXEL_EMIT_MAX_DIST * FROXEL_EMIT_MAX_DIST;
const float FROXEL_EMIT_SCATTER_GAIN = 3.8;

float froxel_emitter_phase(float cos_theta) {
    // Rich two-lobe Mie aerosol phase: bright localized forward halo around
    // torches/lanterns plus atmospheric side-scatter lighting up foggy villages.
    return 0.45 * henyey_greenstein_phase_safe(cos_theta, 0.66)
        + 0.35 * henyey_greenstein_phase_safe(cos_theta, 0.32)
        + 0.20 * isotropic_phase;
}

// Analytic average of phase(cos_theta) / (r(s)^2 + r0^2) over the clamped
// froxel ray segment [d0, d1], split at closest approach into front/back parts
// so distant thick Z-slices preserve lamp halos without missing the peak.
// Returns vec2(seg_atten, dist_near) by value to avoid SPIR-V OpUndef OpPhi.
vec2 froxel_segment_phase_atten(
    vec3 to_emit,
    vec3 world_dir,
    float d0,
    float d1,
    float d_sample
) {
    float ds = max(d1 - d0, 1e-4);
    float t_rel = dot(to_emit, world_dir);
    float dist_sq = dot(to_emit, to_emit);
    float perp_sq = max(dist_sq - t_rel * t_rel, 0.0);

    float s_near = clamp(t_rel, d0 - d_sample, d1 - d_sample);
    float dn_sq = perp_sq + sqr(s_near - t_rel);
    float dist_near = sqrt(max(dn_sq, 1e-6));

    // Smooth core radius that stays vivid near lamps while avoiding 12px blobs
    float r0_sq = max(0.70, 0.10 * ds * ds);
    float h = sqrt(perp_sq + r0_sq);
    float inv_h = rcp(h);
    float a = (d0 - d_sample) - t_rel;
    float b = (d1 - d_sample) - t_rel;

    float af = min(a, 0.0);
    float bf = min(b, 0.0);
    float ab = max(a, 0.0);
    float bb = max(b, 0.0);

    float sum = 0.0;
    if (bf > af) {
        float int_f = atan(bf * inv_h) - atan(af * inv_h);
        float sf = clamp(0.5 * (af + bf), bf - h, bf);
        float cos_f = -sf * inversesqrt(sf * sf + perp_sq + 0.06);
        sum += int_f * froxel_emitter_phase(cos_f);
    }
    if (bb > ab) {
        float int_b = atan(bb * inv_h) - atan(ab * inv_h);
        float sb = clamp(0.5 * (ab + bb), ab, ab + h);
        float cos_b = -sb * inversesqrt(sb * sb + perp_sq + 0.06);
        sum += int_b * froxel_emitter_phase(cos_b);
    }

    return vec2(max0(sum) * (inv_h * rcp(ds)), dist_near);
}

uint froxel_load_emitter_word(int word) {
    uint idx = uint(word);
    return idx < rtgi_emitter_index_buf.length() ? rtgi_emitter_index_buf[idx] : 0u;
}

// Compact 3D voxel visibility DDA for froxel local emitter halos (<= 14 blocks):
// solid cubes and stairs block 100% (roof-tight), slabs test full entry/exit Y
// interval, stained glass tints volumetric halos, and leaves softly attenuate.
vec3 froxel_emitter_visibility(
    vec3 origin,
    ivec3 target_cell,
    vec3 dir,
    float dist
) {
    ivec3 cell = ivec3(floor(origin));
    float max_t = max(dist - 0.02, 0.0);
    if (cell == target_cell || max_t <= 1e-4) {
        return vec3(1.0);
    }

    bvec3 parallel = equal(dir, vec3(0.0));
    vec3 inv_dir = clamp(1.0 / mix(dir, vec3(1.0), parallel), -1e6, 1e6);
    ivec3 istep = ivec3(sign(dir));
    vec3 delta_t = mix(abs(inv_dir), vec3(0.0), parallel);
    vec3 plane = vec3(cell) + vec3(greaterThan(dir, vec3(0.0)));
    vec3 boundary = mix((plane - origin) * inv_dir, vec3(1e6), parallel);

    vec3 trans = vec3(1.0);
    float t = 0.0;
    int budget = min(22, int(ceil(max_t * dot(abs(dir), vec3(1.0)))) + 2);

    for (int step = 0; step < budget; ++step) {
        float crossing = min_of(boundary);
        if (crossing >= max_t) {
            break;
        }
        bvec3 axes = equal(boundary, vec3(crossing));
        cell += ivec3(axes) * istep;
        if (cell == target_cell || !is_inside_voxel_grid(cell)) {
            break;
        }
        boundary += vec3(axes) * delta_t;
        t = crossing;

        uint payload = texelFetch(voxel_sampler, cell, 0).r;
        if (payload != 0u && (payload >> 31u) == 0u) {
            uint block_id = (payload >> 24u) & 0x7Fu;
            if (81u <= block_id && block_id <= 96u) {
                trans *= voxel_tint_color(block_id - 81u);
                if (max_of(trans) <= 1e-3) {
                    trans = vec3(0.0);
                    break;
                }
            } else if (block_id == 5u) {
                trans *= 0.72;
            } else if (((payload >> 23u) & 1u) == 0u) {
                uint shape = (payload >> 19u) & 0xFu;
                if (shape == VOXEL_SHAPE_CUBE
                    || shape == VOXEL_SHAPE_STAIRS_B_N
                    || shape >= VOXEL_SHAPE_STAIRS_B_E) {
                    trans = vec3(0.0);
                    break;
                } else if (shape == VOXEL_SHAPE_SLAB_BOTTOM
                    || shape == VOXEL_SHAPE_SLAB_TOP) {
                    float t_exit = min(min_of(boundary), max_t);
                    float y_a = origin.y + dir.y * t - float(cell.y);
                    float y_b = origin.y + dir.y * t_exit - float(cell.y);
                    if (shape == VOXEL_SHAPE_SLAB_TOP
                        ? (max(y_a, y_b) >= 0.5)
                        : (min(y_a, y_b) <= 0.5)) {
                        trans = vec3(0.0);
                        break;
                    }
                }
            }
        }
    }
    return max0(trans * rec709_to_rec2020);
}

// Local 2x2x2 Level-2 (32^3) antithetic-stratified sampling of placed emitters
// via bufferObject.4 (rtgi_emitter_index_buf). Every emitter within R = 14 blocks
// is guaranteed inside the 2x2x2 L2 window (exact C^1 seam-free). Traces visibility
// strictly from the depth-clamped froxel point vpos so indoor lights never leak
// through roofs or thin walls, while letting outdoor lamps dramatically light fog.
// Returns vec4(scatter_contrib, has_nearby_emitters ? 1.0 : 0.0) by value.
vec4 froxel_local_emitter_scattering(
    ivec3 cell,
    vec3 scene_pos,
    vec3 world_dir,
    float d0,
    float d1,
    float d_sample,
    vec3 medium_scatter_coeff,
    vec3 medium_ext_coeff,
    bool inside_solid
) {
    bool has_nearby_emitters = false;
    if (EMISSION_STRENGTH <= 0.0
        || inside_solid
        || max_of(medium_scatter_coeff) <= 1e-6) {
        return vec4(0.0);
    }
    if (froxel_load_emitter_word(emitter_level_offset(EMITTER_ROOT_LEVEL)) == 0u) {
        return vec4(0.0);
    }

    vec3 vpos = scene_to_voxel_space(scene_pos);
    float border_dist = min(min_of(vpos), min_of(rt_voxel_size_f - vpos));
    if (border_dist <= 0.0) {
        return vec4(0.0);
    }
    float border_fade = clamp01(border_dist * 0.125);

    const ivec3 l2_size = emitter_level_size(2);
    const ivec3 l1_size = emitter_level_size(1);
    const int l0_off = emitter_leaf_count * emitter_mask_words;
    const int l1_off = l0_off + emitter_leaf_count;
    const int l2_off = l1_off + emitter_level_count(1);

    ivec3 l2_base = clamp(
        (ivec3(floor(vpos)) - 16) >> 5,
        ivec3(0),
        max(l2_size - 2, ivec3(0))
    );
    ivec3 vpos_cell = ivec3(floor(vpos));

    // Break the 64-frame STBN texture cycle with an R4 low-discrepancy epoch
    // shift so stochastic sampling never repeats periodic patterns in place.
    vec4 stbn_raw = texelFetch(
        stbn_tex,
        ivec3(
            (cell.xy + ivec2(cell.z * 11 + 19, cell.z * 17 + 37)) & 63,
            (frameCounter + 23) & 63
        ),
        0
    );
    float stbn_epoch = float(((frameCounter + 23) >> 6) & 1023);
    vec4 stbn_base = fract(
        stbn_raw + stbn_epoch * vec4(0.75487766, 0.56984029, 0.43015971, 0.32471795)
    );

    vec3 eff_scatter = min(medium_scatter_coeff, vec3(0.015)) * FROXEL_EMIT_SCATTER_GAIN;
    float ds_guard = max(d1 - d0, 1.0);
    float max_lum = max(max_of(eff_scatter) * 55.0, 0.35) * rcp(ds_guard);

    vec3 total_contrib = vec3(0.0);
    int samples_taken = 0;

    // 2 antithetic-stratified samples across all distances (no hard 64 m noise cliff;
    // froxels without nearby emitters already early-out before entering this loop).
    int max_samples = 2 + int(frameCounter < -1);
    for (int s = 0; s < max_samples; ++s) {
        vec4 stbn_e = (s == 0)
            ? stbn_base
            : fract(stbn_base + vec4(0.5, 0.5, 0.5, 0.5));

        ivec3 coord = l2_base;
        float pmf = 1.0;
        bool found = true;

        for (int level = 2; level >= 0; --level) {
            ivec3 size = (level == 2) ? l2_size : ((level == 1) ? l1_size : emitter_leaf_size);
            int offset = (level == 2) ? l2_off : ((level == 1) ? l1_off : l0_off);
            ivec3 first = (level == 2) ? coord : (coord * 2);
            float side = float(8 << level);
            float min_dist_sq = sqr(0.125 * side);
            float u = clamp(
                (level == 2) ? stbn_e.x : ((level == 1) ? stbn_e.y : stbn_e.z),
                0.0,
                0.99999994
            );

            float total = 0.0;
            float chosen_w = 0.0;
            int chosen = -1;
            for (int i = 0; i < 8; ++i) {
                ivec3 child = first + ivec3(i & 1, (i >> 1) & 1, i >> 2);
                if (all(lessThan(child, size))) {
                    vec3 lo = vec3(child) * side;
                    vec3 hi = min(lo + side, rt_voxel_size_f);
                    vec3 delta = vpos - clamp(vpos, lo, hi);
                    float dist_sq = dot(delta, delta);
                    if (dist_sq < FROXEL_EMIT_MAX_DIST_SQ) {
                        uint cnt = froxel_load_emitter_word(offset + emitter_flatten(child, size));
                        if (cnt > 0u) {
                            float w_fade = clamp01(1.0 - dist_sq * (1.0 / FROXEL_EMIT_MAX_DIST_SQ));
                            float w = float(cnt) * (0.12 + 0.88 * w_fade)
                                / (0.65 + max(dist_sq, min_dist_sq));
                            total += w;
                            if (chosen < 0) {
                                chosen = i;
                                chosen_w = w;
                            } else {
                                float thresh = clamp(w / total, 1e-30, 1.0);
                                if (u < thresh) {
                                    chosen = i;
                                    chosen_w = w;
                                    u = min(u / thresh, 0.99999994);
                                } else {
                                    u = min((u - thresh) / max(1.0 - thresh, 1e-30), 0.99999994);
                                }
                            }
                        }
                    }
                }
            }
            if (chosen < 0 || total <= 0.0 || chosen_w <= 0.0) {
                found = false;
                break;
            }
            pmf *= chosen_w / total;
            coord = first + ivec3(chosen & 1, (chosen >> 1) & 1, chosen >> 2);
        }

        if (!found) {
            if (s == 0) {
                return vec4(0.0);
            }
            samples_taken++;
            continue;
        }

        int leaf_index = emitter_flatten(coord, emitter_leaf_size);
        uint leaf_cnt = froxel_load_emitter_word(l0_off + leaf_index);
        if (leaf_cnt == 0u) {
            samples_taken++;
            continue;
        }
        has_nearby_emitters = true;

        uint rank = min(uint(stbn_e.w * float(leaf_cnt)), leaf_cnt - 1u);
        ivec3 emit_cell = ivec3(-1);
        int first_word = leaf_index * emitter_mask_words;
        for (int word = 0; word < emitter_mask_words; ++word) {
            uint mask = froxel_load_emitter_word(first_word + word);
            uint wc = uint(bitCount(mask));
            if (rank < wc) {
                for (uint skip = 0u; skip < rank; ++skip) {
                    mask &= mask - 1u;
                }
                int local = word * 32 + findLSB(mask);
                emit_cell = coord * 8 + emitter_unflatten(local, ivec3(8));
                break;
            }
            rank -= wc;
        }
        samples_taken++;
        if (emit_cell.x < 0) {
            continue;
        }
        pmf /= float(leaf_cnt);

        uint payload = texelFetch(voxel_sampler, emit_cell, 0).r;
        if ((payload >> 31u) != 0u) {
            uint block_id = voxel_block_id(payload);
            EmitterBox box = voxel_emitter_box_from_payload(payload);
            vec3 rel = vpos - vec3(emit_cell);
            vec3 sides = vec3(greaterThan(rel, box.hi)) - vec3(lessThan(rel, box.lo));

            const float flush_eps = 0.03;
            if (sides.x != 0.0
                && ((sides.x > 0.0 && box.hi.x >= 1.0 - flush_eps)
                    || (sides.x < 0.0 && box.lo.x <= flush_eps))
                && froxel_is_opaque_terrain_voxel(emit_cell + ivec3(int(sides.x), 0, 0))) {
                sides.x = 0.0;
            }
            if (sides.y != 0.0
                && ((sides.y > 0.0 && box.hi.y >= 1.0 - flush_eps)
                    || (sides.y < 0.0 && box.lo.y <= flush_eps))
                && froxel_is_opaque_terrain_voxel(emit_cell + ivec3(0, int(sides.y), 0))) {
                sides.y = 0.0;
            }
            if (sides.z != 0.0
                && ((sides.z > 0.0 && box.hi.z >= 1.0 - flush_eps)
                    || (sides.z < 0.0 && box.lo.z <= flush_eps))
                && froxel_is_opaque_terrain_voxel(emit_cell + ivec3(0, 0, int(sides.z)))) {
                sides.z = 0.0;
            }

            vec3 box_areas = emitter_face_areas(box);
            vec3 face_areas = box_areas * abs(sides);
            float total_area = dot(face_areas, vec3(1.0));
            bool in_emit_cell = (vpos_cell == emit_cell);

            if (total_area > 0.0 || in_emit_cell) {
                vec3 target_pos;
                if (total_area > 0.0) {
                    vec2 face_u = fract(stbn_e.xy * vec2(7.31, 11.73) + stbn_e.zw);
                    vec3 aim_local = mix(box.lo, box.hi, vec3(face_u.x, face_u.y, fract(face_u.x + face_u.y)));
                    float pick_f = fract(stbn_e.w * 13.37 + stbn_e.x) * total_area;
                    int axis = (pick_f < face_areas.x) ? 0 : ((pick_f < face_areas.x + face_areas.y) ? 1 : 2);
                    if (face_areas[axis] <= 0.0) {
                        axis = face_areas.y > 0.0 ? 1 : (face_areas.x > 0.0 ? 0 : 2);
                    }
                    aim_local[axis] = (sides[axis] > 0.0) ? box.hi[axis] : box.lo[axis];
                    target_pos = vec3(emit_cell) + aim_local;
                } else {
                    target_pos = vec3(emit_cell) + 0.5 * (box.lo + box.hi);
                }

                vec3 to_emit = target_pos - vpos;
                float dist_sq = dot(to_emit, to_emit);
                vec2 seg_res = froxel_segment_phase_atten(
                    to_emit, world_dir, d0, d1, d_sample
                );
                float seg_atten = seg_res.x;
                float dist_near = seg_res.y;
                if (dist_near < FROXEL_EMIT_MAX_DIST && dist_sq < sqr(FROXEL_EMIT_MAX_DIST + 4.0)) {
                    float dist = sqrt(max(dist_sq, 1e-6));
                    vec3 to_emit_dir = (dist > 1e-3) ? (to_emit / dist) : vec3(0.0, 1.0, 0.0);

                    // Trace visibility strictly from vpos (depth-clamped in front of
                    // roofs/walls) so indoor lights can never jump across roofs.
                    vec3 vis = froxel_emitter_visibility(vpos, emit_cell, to_emit_dir, dist);
                    if (max_of(vis) > 1e-4) {
                        vec3 emit_rad = get_voxel_emission(block_id, box);
                        float proj_area = (total_area > 0.0)
                            ? dot(face_areas, abs(to_emit_dir))
                            : (0.5 * dot(box_areas, vec3(1.0)));

                        float t_rad = clamp01(1.0 - dist_near * (1.0 / FROXEL_EMIT_MAX_DIST));
                        float radial_fade = t_rad * sqrt(t_rad);
                        vec3 med_trans = exp(-medium_ext_coeff * dist_near);
                        vec3 c_val = emit_rad * vis * med_trans * eff_scatter
                            * ((proj_area * seg_atten * radial_fade * border_fade) / max(pmf, 1e-6));

                        float c_lum = max_of(c_val);
                        if (c_lum > max_lum) {
                            c_val *= max_lum / c_lum;
                        }
                        total_contrib += c_val;
                    }
                }
            }
        }

        // Single emitter in local window: exact on sample 0, skip sample 1
        if (s == 0 && pmf >= 0.999) {
            break;
        }
    }

    vec3 res = (samples_taken > 0) ? (total_contrib / float(samples_taken)) : vec3(0.0);
    return vec4(res, has_nearby_emitters ? 1.0 : 0.0);
}
#endif

#if defined WORLD_OVERWORLD
vec2 froxel_overworld_avg_density(
    float y0,
    float y1,
    vec3 world_pos,
    vec2 falloff_start,
    vec2 falloff_half_life,
    float wind_speed_01
) {
    vec2 mul = -rcp(falloff_half_life);
    vec2 add = -mul * falloff_start;
    vec2 H = falloff_half_life * rcp(log(2.0));

    float y_lo = min(y0, y1);
    float y_hi = max(y0, y1);
    float dy = y_hi - y_lo;

    vec2 avg_density;
    if (dy < 1e-4) {
        avg_density = exp2(min(0.5 * (y0 + y1) * mul + add, 0.0));
    } else {
        vec2 below = clamp(falloff_start - y_lo, 0.0, dy);
        vec2 ya = max(vec2(y_lo), falloff_start);
        vec2 yb = max(vec2(y_hi), falloff_start);
        vec2 above = (exp2(ya * mul + add) - exp2(yb * mul + add)) * H;
        avg_density = clamp((below + above) * rcp(dy), vec2(0.0), vec2(1.0));
    }

#ifdef AIR_FOG_CLOUDY_NOISE
    // 3D wind-driven rolling mist wisps (drifts with real cloud wind & world_age,
    // stratified gently by height so mist forms soft 3D banks instead of 2D pillars).
    vec2 mist_drift = clouds_wind_dir * ((2.5 + 9.5 * wind_speed_01) * world_age);
    vec2 p_xz = world_pos.xz - mist_drift;
    float y_shift = world_pos.y * 0.0075;
    float n0 = textureLod(noisetex, p_xz * 0.00085 + vec2(y_shift, -0.6 * y_shift), 0.0).r;
    float n1 = textureLod(noisetex, p_xz * 0.00210 + vec2(-0.8 * y_shift + 0.37, 1.1 * y_shift + 0.19), 0.0).g;
    float wisps = clamp01(0.65 * n0 + 0.35 * n1);
    // Keep rain/storm mist continuous instead of patchy gaps
    float noise_mod = mix(mix(0.38, 1.72, wisps * wisps), mix(0.80, 1.22, wisps), rainStrength);
    avg_density.y *= noise_mod;
#endif

    return avg_density * (0.5 * OVERWORLD_FOG_INTENSITY);
}

vec2 froxel_overworld_sun_airmass(
    float y,
    float mu_light,
    vec2 falloff_start,
    vec2 falloff_half_life
) {
    vec2 H = falloff_half_life * rcp(log(2.0));
    vec2 below = max0(falloff_start - y);
    vec2 above = max0(y - falloff_start);
    vec2 col = (below + H * exp2(-above * rcp(falloff_half_life)))
        * (0.5 * OVERWORLD_FOG_INTENSITY);
    return min(col * rcp(max(mu_light, 0.04)), vec2(80.0));
}
#endif

#if defined WORLD_END
float froxel_end_density(vec3 world_pos) {
    const float falloff_start = 64.0;
    const float falloff_half_life = 7.0;
    const float mul = -rcp(falloff_half_life);
    const float add = -mul * falloff_start;

    float density = exp2(min(world_pos.y * mul + add, 0.0));
    density *= linear_step(0.0, 64.0, world_pos.y);
    return density;
}

vec3 froxel_end_emission(vec3 world_pos) {
    const vec3 main_col = from_srgb(vec3(0.75, 0.33, 1.00)) * END_AMBIENT_I;
    const vec3 alt_col = 0.5 * vec3(0.25, 1.0, 0.5);
    const vec3 wind0 = vec3(1.0, 0.1, 0.5) * 0.01;
    const vec3 wind1 = vec3(-0.7, -0.1, -0.1) * 0.05;

    float base_noise = texture(colortex0, 0.02 * world_pos + wind0 * frameTimeCounter).x;
    float detail_noise = texture(colortex0, 0.04 * world_pos + wind1 * frameTimeCounter).x * 0.8 - 0.4;
    float color_noise = texture(colortex0, 0.02 * world_pos + 0.2).x;

    float density = max0(linear_step(0.6, 0.9, base_noise) + detail_noise);
    float color_mix = linear_step(0.5, 0.7, color_noise);

    float view_dist = distance(world_pos, cameraPosition);
    float fade_near = 1.0 - exp2(-0.1 * view_dist);
    float fade_far = exp2(-0.05 * view_dist);
    float fade_height = exp2(-0.05 * max0(cameraPosition.y - 120.0))
        * linear_step(0.0, 64.0, world_pos.y);

    return mix(main_col, alt_col, color_mix) * (density * fade_near * fade_far * fade_height);
}
#endif

// Trilinear sample from previous frame's local history bank (low-VGPR streaming accumulation)
void froxel_sample_prev_local(
    uint prev_bank_offset,
    vec3 prev_uvw,
    out vec3 out_scatter,
    out vec3 out_ext
) {
    vec3 p = clamp(prev_uvw, vec3(0.0), vec3(1.0)) * FROXEL_DIM_F - 0.5;
    ivec3 i0 = ivec3(floor(p));
    vec3 f = p - vec3(i0);
    ivec2 x01 = clamp(ivec2(i0.x, i0.x + 1), ivec2(0), ivec2(FROXEL_X - 1));
    ivec2 y01 = clamp(ivec2(i0.y, i0.y + 1), ivec2(0), ivec2(FROXEL_Y - 1));
    ivec2 z01 = clamp(ivec2(i0.z, i0.z + 1), ivec2(0), ivec2(FROXEL_Z - 1));

    out_scatter = vec3(0.0);
    out_ext = vec3(0.0);
    for (int zi = 0; zi < 2; ++zi) {
        int zc = (zi == 0) ? z01.x : z01.y;
        float wz = (zi == 0) ? (1.0 - f.z) : f.z;
        for (int yi = 0; yi < 2; ++yi) {
            int yc = (yi == 0) ? y01.x : y01.y;
            float wyz = wz * ((yi == 0) ? (1.0 - f.y) : f.y);
            vec3 s0, e0, s1, e1;
            froxel_load_local(prev_bank_offset, ivec3(x01.x, yc, zc), s0, e0);
            froxel_load_local(prev_bank_offset, ivec3(x01.y, yc, zc), s1, e1);
            out_scatter += mix(s0, s1, f.x) * wyz;
            out_ext += mix(e0, e1, f.x) * wyz;
        }
    }
}

void main() {
    ivec3 cell = ivec3(gl_GlobalInvocationID.xyz);
    if (any(greaterThanEqual(cell, FROXEL_DIM))) {
        return;
    }

    float z_far = froxel_current_max_dist(far, isEyeInWater);
    float z_scale = froxel_z_scale(z_far);

    // Slice depth bounds (positive linear view-space Z)
    float u0 = float(cell.z) / float(FROXEL_Z);
    float u1 = float(cell.z + 1) / float(FROXEL_Z);
    float z0 = froxel_u_to_z(u0, z_scale);
    float z1 = froxel_u_to_z(u1, z_scale);

    // Spatiotemporal blue noise jitter in Z (and tiny sub-froxel XY)
    int noise_frame = frameCounter & 63;
    vec4 stbn = texelFetch(
        stbn_tex,
        ivec3((cell.xy + ivec2(cell.z * 7, cell.z * 13)) & 63, noise_frame),
        0
    );
    float dither_z = stbn.x;

    vec2 uv_center = (vec2(cell.xy) + 0.5) / FROXEL_DIM_F.xy;
    vec2 uv_jitter = clamp(
        (vec2(cell.xy) + mix(vec2(0.2), vec2(0.8), stbn.yz)) / FROXEL_DIM_F.xy,
        vec2(1e-4),
        vec2(1.0 - 1e-4)
    );

    // Unproject view-space ray direction (un-jittered frustum space)
    vec3 ndc_ray = vec3(uv_jitter * 2.0 - 1.0, 1.0);
    vec4 view_ray_h = gbufferProjectionInverse * vec4(ndc_ray, 1.0);
    vec3 view_dir = normalize(view_ray_h.xyz / max(abs(view_ray_h.w), 1e-6));
    float inv_neg_vz = rcp(max(-view_dir.z, 1e-4));

    vec3 world_dir = normalize(mat3(gbufferModelViewInverse) * view_dir);
    vec3 eye_scene = gbufferModelViewInverse[3].xyz;
    vec3 world_start = eye_scene + cameraPosition;

    float z_sample = mix(z0, z1, dither_z);
    float d_sample = z_sample * inv_neg_vz;
    float d0 = z0 * inv_neg_vz;
    float d1 = z1 * inv_neg_vz;

    vec3 scene_pos = eye_scene + world_dir * d_sample;
    vec3 world_pos = world_start + world_dir * d_sample;

    vec3 light_color = texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb;
#if defined WORLD_OVERWORLD
    vec3 ambient_color = (isEyeInWater == 1)
        ? texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb * pi
        : texelFetch(colortex4, ivec2(sky_meta_x, 1), 0).rgb;
#else
    vec3 ambient_color = texelFetch(colortex4, ivec2(sky_meta_x, 1), 0).rgb;
#endif

    bool inside_solid = froxel_inside_solid_voxel(scene_pos);

    vec3 scatter_per_m = vec3(0.0);
    vec3 ext_per_m = vec3(0.0);
    vec3 local_emit_scatter_coeff = vec3(0.0);
    float held_density_hint = 0.0;
    float vis_fade = clamp01(1.0 - blindness - darknessFactor);

    if (isEyeInWater == 1) {
        // ---- Underwater Volumetric Fog (exact parity with water_fog_vl.glsl) ----
        const vec2 caustics_dir_0 = vec2(cos(0.5), sin(0.5));
        const vec2 caustics_dir_1 = vec2(cos(3.0), sin(3.0));
        const vec3 scattering_coeff = vec3(WATER_SCATTERING_UNDERWATER) * 0.85;

        vec3 absorption_coeff = vec3(
            WATER_ABSORPTION_R_UNDERWATER,
            WATER_ABSORPTION_G_UNDERWATER,
            WATER_ABSORPTION_B_UNDERWATER
        ) * rec709_to_working_color * 0.85;

#if defined WORLD_OVERWORLD || defined WORLD_END
        int shadow_res = int(float(shadowMapResolution) * MC_SHADOW_QUALITY);
        float shadow_depth_scale
            = -shadowProjectionInverse[2].z * rcp(SHADOW_DEPTH_SCALE);

#if defined WORLD_OVERWORLD && defined BIOME_WATER_COLOR
        vec3 cam_shadow_pos = distort_shadow_space(
            project_ortho(shadowProjection, transform(shadowModelView, eye_scene))
        ) * 0.5 + 0.5;
        if (clamp01(cam_shadow_pos.xy) == cam_shadow_pos.xy) {
            ivec2 cam_texel = clamp(
                ivec2(cam_shadow_pos.xy * float(shadow_res)),
                ivec2(0),
                ivec2(shadow_res - 1)
            );
            vec4 cam_sc = texelFetch(shadowcolor0, cam_texel, 0);
            if (cam_sc.a > 0.5) {
                const vec3 raw_surface_abs
                    = vec3(WATER_ABSORPTION_R, WATER_ABSORPTION_G, WATER_ABSORPTION_B)
                    * rec709_to_working_color;
                float base_mean = dot(raw_surface_abs, vec3(0.32, 0.42, 0.26));
                vec3 base_surface_abs = mix(vec3(base_mean), raw_surface_abs, 0.42);
                vec3 biome_delta = cam_sc.rgb * 2.0 - base_surface_abs;
                absorption_coeff = max(
                    absorption_coeff + biome_delta * 0.45,
                    vec3(0.015)
                );
            }
        }
#endif
#endif

        vec3 extinction_coeff = absorption_coeff + scattering_coeff;

        vec3 uw_light_dir = light_dir;
#ifdef SNELLS_WINDOW
        if (light_dir.y > 0.0) {
            const float air_over_water = 1.000293 / 1.333;
            uw_light_dir = -refract(-light_dir, vec3(0.0, 1.0, 0.0), air_over_water);
        }
        vec3 caustics_t = abs(uw_light_dir.y) > 0.999
            ? vec3(1.0, 0.0, 0.0)
            : normalize(cross(vec3(0.0, 1.0, 0.0), uw_light_dir));
        vec3 caustics_b = cross(caustics_t, uw_light_dir);
        vec3 wp_mod = mod(world_pos, 512.0);
        vec2 caustics_pos = vec2(dot(wp_mod, caustics_t), dot(wp_mod, caustics_b));
#else
        vec2 caustics_pos = (mat3(shadowModelView) * mod(world_pos, 512.0)).xy;
#endif

#if defined WORLD_OVERWORLD || defined WORLD_END
        vec3 shadow_pos = project_ortho(
            shadowProjection,
            transform(shadowModelView, scene_pos)
        );
        vec3 shadow_screen_pos = distort_shadow_space(shadow_pos) * 0.5 + 0.5;
        bool in_shadow_map = clamp01(shadow_screen_pos) == shadow_screen_pos;
        float shadow = inside_solid
            ? 0.0
            : (in_shadow_map ? texture(shadowtex1, shadow_screen_pos) : 1.0);

        float distance_traveled = 0.0;
        if (in_shadow_map) {
            ivec2 shadow_texel = clamp(
                ivec2(shadow_screen_pos.xy * float(shadow_res)),
                ivec2(0),
                ivec2(shadow_res - 1)
            );
            float depth0 = texelFetch(shadowtex0, shadow_texel, 0).x;
            distance_traveled = abs(depth0 - shadow_screen_pos.z) * shadow_depth_scale;
        }
        float distance_traveled_sky = min(
            distance_traveled * max0(light_dir.y),
            15.0 - 15.0 * eye_skylight + max0(eyeAltitude - world_pos.y)
        );
#else
        float shadow = 1.0;
        float distance_traveled = 0.0;
        float distance_traveled_sky
            = 15.0 - 15.0 * eye_skylight + max0(eyeAltitude - world_pos.y);
#endif

        vec3 light_trans = exp(-extinction_coeff * distance_traveled) * shadow;
        vec3 sky_trans = exp(-extinction_coeff * distance_traveled_sky);

        float t = frameTimeCounter * 0.25;
        float caustics = 0.67 * texture(noisetex, (caustics_pos + caustics_dir_0 * t) * 0.02).y
            + 0.33 * texture(noisetex, (caustics_pos + caustics_dir_1 * t) * 0.04).y;
        caustics = linear_step(0.38, 0.52, caustics) + 0.18;

        vec3 direct_term = light_color * caustics;
        float LoV = dot(world_dir, uw_light_dir);
        float aniso = 1.0;
        float weight = 1.0;
        vec3 ms_sum = vec3(0.0);
        for (int m = 0; m < 4; ++m) {
            float p_dir = (0.7 * henyey_greenstein_phase(LoV, 0.5 * aniso)
                + 0.3 * isotropic_phase) * weight;
            float p_sky = isotropic_phase * weight;
            ms_sum += direct_term * p_dir * light_trans
                + ambient_color * p_sky * sky_trans;
            light_trans = sqrt(light_trans);
            sky_trans = sqrt(sky_trans);
            aniso *= 0.5;
            weight *= 0.5;
        }

        ext_per_m = extinction_coeff;
        scatter_per_m = ms_sum * scattering_coeff;
        local_emit_scatter_coeff = scattering_coeff * vis_fade;
        held_density_hint = max_of(scattering_coeff);
    } else if (isEyeInWater == 0) {
#if defined WORLD_OVERWORLD
        // ---- Overworld Air Volumetric Fog + Light Volumetric Cave Fog ----
        // Frame-uniform fog & weather parameters precomputed once in deferred2_b.csh
        float cloud_base_y = SEA_LEVEL + CLOUDS_VOLUMETRIC_ALTITUDE * rcp(CLOUDS_SCALE);
        float volume_top = max(air_fog_volume_top, cloud_base_y + 24.0);

        float y0 = world_start.y + world_dir.y * d0;
        float y1 = world_start.y + world_dir.y * d1;
        float y_mid = 0.5 * (y0 + y1);

        // World-space dust scattering baseline for underground caves / interiors
        vec3 cave_dust = vec3(0.0022 * OVERWORLD_FOG_INTENSITY)
            * smoothstep(SEA_LEVEL + 4.0, SEA_LEVEL - 4.0, y_mid);
        local_emit_scatter_coeff = cave_dust * vis_fade;

        // Keep full mist right down to water surfaces (y=63) and open canyons below
        // SEA_LEVEL (where biome_cave == 0), while blocking outdoor daytime/sunset
        // air fog inside enclosed underground caves (biome_cave > 0 & y < SEA_LEVEL).
        float outdoor_cave_mask = 1.0
            - biome_cave * smoothstep(SEA_LEVEL, SEA_LEVEL - 5.0, y_mid);
        if (min(y0, y1) <= volume_top && outdoor_cave_mask > 1e-4) {
            vec3 shadow_pos = project_ortho(
                shadowProjection,
                transform(shadowModelView, scene_pos)
            );
            vec3 shadow_screen_pos = distort_shadow_space(shadow_pos) * 0.5 + 0.5;
            bool in_shadow_map = clamp01(shadow_screen_pos) == shadow_screen_pos;
            float opaque_shadow = inside_solid
                ? 0.0
                : (in_shadow_map ? texture(shadowtex1, shadow_screen_pos) : outdoor_cave_mask);

            // Antithetic 2nd shadow tap on thick distant froxels (dz > 3.5 m, i.e. z > ~42 m)
            // cuts shadow-edge variance in half across large distant slices.
            if (!inside_solid && in_shadow_map && (d1 - d0) > 3.5) {
                float d_alt = mix(d0, d1, fract(dither_z + 0.5));
                vec3 sp_alt = distort_shadow_space(
                    project_ortho(shadowProjection, transform(shadowModelView, eye_scene + world_dir * d_alt))
                ) * 0.5 + 0.5;
                if (clamp01(sp_alt) == sp_alt) {
                    opaque_shadow = 0.5 * (opaque_shadow + texture(shadowtex1, sp_alt));
                }
            }

#if defined AIR_FOG_COLORED_LIGHT_SHAFTS && defined SHADOW_COLOR
            vec3 shadow = vec3(opaque_shadow);
            if (!inside_solid && in_shadow_map && opaque_shadow > eps) {
                int shadow_res = int(float(shadowMapResolution) * MC_SHADOW_QUALITY);
                ivec2 shadow_texel = clamp(
                    ivec2(shadow_screen_pos.xy * float(shadow_res)),
                    ivec2(0),
                    ivec2(shadow_res - 1)
                );
                float depth0 = texelFetch(shadowtex0, shadow_texel, 0).x;
                vec4 sc = texelFetch(shadowcolor0, shadow_texel, 0);
                vec3 col = clamp01(sc.rgb * 4.0);
                float color_weight = step(depth0, shadow_screen_pos.z)
                    * step(eps, max_of(col)) * step(sc.a, 0.5);
                col = col * color_weight + (1.0 - color_weight);
                shadow *= col;
            }
#else
            vec3 shadow = vec3(opaque_shadow);
#endif

            // Purely world-space 3D sky-hemisphere visibility (zero camera-position
            // eye_skylight / biome_cave dependence so fog never pulses as you walk).
            float voxel_sky_vis = 1.0;
            if (!inside_solid && y_mid <= SEA_LEVEL + 160.0) {
                voxel_sky_vis = froxel_voxel_sky_visibility(scene_pos, stbn, opaque_shadow);
            }

            float sky_vis = inside_solid ? 0.0 : voxel_sky_vis;
            float enclosed_atten = clamp01(max(voxel_sky_vis, opaque_shadow));
            float air_ext_scale = mix(0.02, 1.0, enclosed_atten);

            // Morning evaporation mist hovering over open rivers, lakes, and oceans
            // (skips small puddles; clings to water surface y = SEA_LEVEL..+20 m).
            float ow_weather_wind = cloud_d1_fog_rayleigh.w;
            float water_mist_ext = 0.0;
            float is_morning = smoothstep(-0.05, 0.15, sun_dir.x);
            float morning_elev = smoothstep(-0.10, 0.02, sun_dir.y)
                * (1.0 - smoothstep(0.16, 0.36, sun_dir.y));
            float morning_time = max(time_sunrise, is_morning * morning_elev);
            float morning_water_w = morning_time
                * mix(0.35, 1.0, 1.0 - smoothstep(0.25, 0.85, ow_weather_wind))
                * (1.0 - 0.70 * biome_arid)
                * (1.0 - 0.75 * rainStrength)
                * clamp(WEATHER_FOG_INTENSITY, 0.0, 1.5);
            if (morning_water_w > 0.01
                && !inside_solid
                && sky_vis > 0.15
                && y_mid >= SEA_LEVEL - 0.5
                && y_mid <= SEA_LEVEL + 24.0) {
                float basin = froxel_open_water_basin(scene_pos, stbn);
                if (basin > 0.005) {
                    float h_above_water = max0(y_mid - SEA_LEVEL);
                    float v_prof = exp2(-h_above_water * (1.0 / 5.5))
                        * (1.0 - smoothstep(16.0, 24.0, h_above_water));
                    vec2 wm_drift = clouds_wind_dir * ((2.0 + 7.0 * ow_weather_wind) * world_age);
                    vec2 wm_p = world_pos.xz - wm_drift;
                    float wn0 = textureLod(noisetex, wm_p * 0.0014 + vec2(0.13, 0.41), 0.0).r;
                    float wn1 = textureLod(noisetex, wm_p * 0.0036 + vec2(h_above_water * 0.015, -0.27), 0.0).g;
                    float w_wisps = mix(0.55, 1.55, clamp01(0.65 * wn0 + 0.35 * wn1));
                    water_mist_ext = 0.0095 * morning_water_w * basin * v_prof * w_wisps
                        * (0.5 * OVERWORLD_FOG_INTENSITY);
                }
            }

            // Load precomputed Overworld fog parameters locally after heavy branches
            // so their SGPRs are never held across shadow/voxel/water-basin loops.
            vec4 fog_falloff = cloud_d1_fog_falloff;
            vec2 density = froxel_overworld_avg_density(
                y0, y1, world_pos, fog_falloff.xy, fog_falloff.zw, ow_weather_wind
            ) * outdoor_cave_mask;
            vec2 sun_am = froxel_overworld_sun_airmass(
                y_mid, light_dir.y, fog_falloff.xy, fog_falloff.zw
            );

            vec3 rayleigh_coeff = cloud_d1_fog_rayleigh.rgb;
            vec4 mie_scat_pack = cloud_d1_fog_mie_scat;
            vec3 mie_ext_coeff = cloud_d1_fog_mie_ext.rgb;

            vec3 sun_fog_trans = exp(
                -0.75 * (rayleigh_coeff * sun_am.x + mie_ext_coeff * sun_am.y)
            );

#ifdef CLOUD_SHADOWS
            float step_cloud_shadow = get_cloud_shadows_fast(colortex8, scene_pos);
#else
            const float step_cloud_shadow = 1.0;
#endif

            // 4-order multiple scattering phase sums
            float LoV = dot(world_dir, light_dir);
            float rayleigh_ms_phase = 0.0;
            float mie_ms_phase = 0.0;
            float scatter_amount = 1.0;
            float anisotropy = 1.0;
            for (int m = 0; m < 4; ++m) {
                float mp = 0.7 * henyey_greenstein_phase(LoV, 0.5 * anisotropy)
                    + 0.3 * henyey_greenstein_phase(LoV, -0.2 * anisotropy);
                rayleigh_ms_phase += scatter_amount * isotropic_phase;
                mie_ms_phase += scatter_amount * mp;
                scatter_amount *= 0.5;
                anisotropy *= 0.7;
            }

            vec3 rayleigh_s = rayleigh_coeff * density.x;
            vec3 mie_s = mie_scat_pack.rgb * density.y + vec3(0.92 * water_mist_ext);

            vec3 sun_term = (rayleigh_s * rayleigh_ms_phase + mie_s * mie_ms_phase)
                * light_color * shadow * step_cloud_shadow * sun_fog_trans;
            vec3 sky_term = (rayleigh_s + mie_s) * (2.0 * isotropic_phase)
                * air_fog_ambient_color() * sky_vis;

            vec3 air_scatter = sun_term + sky_term;

#ifdef CLOUD_SHADOWS
            float sunset_shaft = linear_step(0.0, 0.9, exp(-110.0 * sqr(sun_dir.y - 0.05)))
                * smoothstep(-0.01, 0.03, sun_dir.y);
            float humid_shaft = clamp01(0.55 * mie_scat_pack.w + 0.35 * rainStrength);
            float shaft_amount = clamp01(
                max(sunset_shaft, humid_shaft) + 0.35 * sunset_shaft * humid_shaft
            ) * (1.0 - 0.65 * rainStrength) * smoothstep(0.005, 0.03, light_dir.y);
            if (shaft_amount > eps && !inside_solid) {
                float shaft_alt = linear_step(SEA_LEVEL + 16.0, SEA_LEVEL + 72.0, y_mid)
                    * (1.0 - smoothstep(cloud_base_y - 48.0, cloud_base_y, y_mid));
                float shaft_dist = smoothstep(48.0, 200.0, d_sample)
                    * exp(-0.0006 * d_sample);
                float shaft_phase = min(henyey_greenstein_phase(LoV, 0.84), 3.0);
                float shaft_coeff = 0.000030 * shaft_amount * OVERWORLD_FOG_INTENSITY;
                air_scatter += shadow * step_cloud_shadow * sun_fog_trans
                    * (shaft_alt * shaft_dist * shaft_coeff * shaft_phase) * light_color;
            }
#endif

            // Weather-gated rose-gold twilight air glow (rich on clear/cumulus/stratiform
            // sunsets, fading smoothly out in heavy rain/storms)
            float heavy_overcast = smoothstep(0.0022, 0.0050, max_of(mie_ext_coeff));
            float twilight_band = smoothstep(-0.085, -0.015, sun_dir.y)
                * (1.0 - smoothstep(0.025, 0.11, sun_dir.y));
            float twilight_clear = (1.0 - 0.85 * rainStrength) * (1.0 - 0.55 * heavy_overcast);
            float twilight_glow = 0.72 * twilight_band * twilight_clear;
            vec3 twilight_tint = mix(vec3(1.0), vec3(1.14, 0.94, 1.03), twilight_band * twilight_clear);
            air_scatter *= twilight_tint * (1.0 + twilight_glow) * vis_fade;

            ext_per_m += (rayleigh_coeff * density.x
                + mie_ext_coeff * density.y
                + vec3(water_mist_ext)) * air_ext_scale;
            scatter_per_m += air_scatter;

            vec3 interior_dust = vec3(0.0022 * OVERWORLD_FOG_INTENSITY)
                * max(1.0 - sky_vis, smoothstep(SEA_LEVEL + 4.0, SEA_LEVEL - 4.0, y_mid));
            local_emit_scatter_coeff = max(rayleigh_s + mie_s, interior_dust) * vis_fade;
        }

        held_density_hint = max_of(ext_per_m) + 0.004 * biome_cave;

#elif defined WORLD_NETHER
        // ---- Nether Light Volumetric Fog (softer than legacy common_fog + subtle 3D wisps) ----
        float worley = texture(
            colortex0,
            0.015 * world_pos + vec3(0.004, -0.007, 0.003) * frameTimeCounter
        ).r;
        float height_mod = mix(0.80, 1.15, smoothstep(96.0, 28.0, world_pos.y));
        float nether_ext = 0.0055 * NETHER_FOG_INTENSITY * height_mod * (0.82 + 0.36 * worley);

        ext_per_m = vec3(nether_ext);
        scatter_per_m = ambient_color * (nether_ext * 0.82) * vis_fade;
        local_emit_scatter_coeff = vec3(nether_ext * 0.72) * vis_fade;
        held_density_hint = nether_ext;

#elif defined WORLD_END
        // ---- End Volumetric Fog (exact parity with end_fog_vl.glsl) ----
        const vec3 end_color = from_srgb(vec3(0.75, 0.33, 1.00));
        const float density_scale = 0.01;
        const vec3 absorption_coeff = exp2(-end_color) * density_scale;
        const vec3 scattering_coeff = vec3(1.0) * density_scale;
        const vec3 extinction_coeff = absorption_coeff + scattering_coeff;

        local_emit_scatter_coeff = vec3(0.0022) * vis_fade;
        if (world_pos.y >= 0.0 && world_pos.y <= 256.0) {
            vec3 shadow_pos = project_ortho(
                shadowProjection,
                transform(shadowModelView, scene_pos)
            );
            vec3 shadow_screen_pos = distort_shadow_space(shadow_pos) * 0.5 + 0.5;
            bool in_shadow_map = clamp01(shadow_screen_pos) == shadow_screen_pos;
            float shadow = inside_solid
                ? 0.0
                : (in_shadow_map ? texture(shadowtex1, shadow_screen_pos) : 1.0);

            float density = froxel_end_density(world_pos);
            float LoV = dot(world_dir, light_dir);

            float anisotropy = 1.0;
            float scattering_amount = 1.0;
            vec3 ms_scat = vec3(0.0);
            for (int m = 0; m < 4; ++m) {
                float mie_phase = 0.7 * henyey_greenstein_phase(LoV, 0.5 * anisotropy)
                    + 0.3 * isotropic_phase;
                ms_scat += (light_color * mie_phase * shadow
                    + ambient_color * isotropic_phase) * scattering_amount;
                anisotropy *= 0.5;
                scattering_amount *= 0.5;
            }

            // 0.75 extinction factor matches legacy pow(transmittance, vec3(0.75))
            ext_per_m = extinction_coeff * (density * 0.75);
            scatter_per_m = ms_scat * (density * scattering_coeff);
#ifdef END_GLOW
            scatter_per_m += 4.0 * froxel_end_emission(world_pos);
#endif
            local_emit_scatter_coeff = max(density * scattering_coeff, vec3(0.0022)) * vis_fade;
        }

        held_density_hint = max_of(ext_per_m) + 0.003;
#endif
    }

    // Single call-site held light + local RT emitters (keeps VGPRs & code size compact)
    scatter_per_m += froxel_held_light_scattering(
        scene_pos, world_dir, held_density_hint, inside_solid
    );
    bool has_nearby_emitters = false;
#ifdef RTGI_EMITTER_SAMPLING
    // Depth-aware froxel culling & front-side clamping against opaque depthtex1:
    // 1) Completely skips froxels hidden behind opaque roofs/walls/terrain.
    // 2) Clamps boundary slices straddling a roof/wall strictly to the camera-facing
    //    side so indoor torches can never bleed out across thin roofs or walls.
    vec2 duv = 0.35 / FROXEL_DIM_F.xy;
    vec2 d_uv_scale = vec2(taau_render_scale);
    float rd0 = textureLod(depthtex1, clamp01(uv_center + vec2(-duv.x, -duv.y)) * d_uv_scale, 0.0).r;
    float rd1 = textureLod(depthtex1, clamp01(uv_center + vec2( duv.x, -duv.y)) * d_uv_scale, 0.0).r;
    float rd2 = textureLod(depthtex1, clamp01(uv_center + vec2(-duv.x,  duv.y)) * d_uv_scale, 0.0).r;
    float rd3 = textureLod(depthtex1, clamp01(uv_center + vec2( duv.x,  duv.y)) * d_uv_scale, 0.0).r;
    float max_raw_depth = max(max(rd0, rd1), max(rd2, rd3));
    float max_surface_z = (max_raw_depth >= 0.99999)
        ? (z_far + 100.0)
        : max0(screen_to_view_space_depth(gbufferProjectionInverse, max_raw_depth));

    if (z0 <= max_surface_z + 0.15) {
        float max_surf_d = max_surface_z * inv_neg_vz;
        float d1_emit = min(d1, max_surf_d);
        float d_sample_emit = clamp(d_sample, d0, max(d0, max_surf_d - 0.12));
        vec3 scene_pos_emit = eye_scene + world_dir * d_sample_emit;
        bool inside_solid_emit = (d_sample_emit == d_sample)
            ? inside_solid
            : froxel_inside_solid_voxel(scene_pos_emit);
        vec4 emit_res = froxel_local_emitter_scattering(
            cell,
            scene_pos_emit,
            world_dir,
            d0,
            max(d1_emit, d0 + 1e-3),
            d_sample_emit,
            local_emit_scatter_coeff,
            ext_per_m,
            inside_solid_emit
        );
        scatter_per_m += emit_res.rgb;
        has_nearby_emitters = emit_res.w > 0.5;
    }
#endif

    // ---- Temporal Reprojection (local per-meter history) ----
    int curr_parity = frameCounter & 1;
    int prev_parity = curr_parity ^ 1;
    uint curr_bank = froxel_hist_bank_offset(curr_parity);
    uint prev_bank = froxel_hist_bank_offset(prev_parity);

    bool history_valid = froxel_hdr[0] == uint(frameCounter - 1)
        && froxel_hdr[1] == uint(isEyeInWater)
        && froxel_hdr[3] == FROXEL_DIM_TAG
        && froxel_hdr[5] == uint(FROXEL_QUALITY);

    vec3 cam_delta = camera_delta();
    if (dot(cam_delta, cam_delta) > 64.0) { // > 8 m teleport reset
        history_valid = false;
    }

    if (history_valid) {
        float prev_z_far = uintBitsToFloat(froxel_hdr[2]);
        // Reproject un-jittered cell center into previous frame's froxel volume
        vec3 center_ndc = vec3(uv_center * 2.0 - 1.0, 1.0);
        vec4 center_vh = gbufferProjectionInverse * vec4(center_ndc, 1.0);
        vec3 center_vdir = normalize(center_vh.xyz / max(abs(center_vh.w), 1e-6));
        float z_mid = 0.5 * (z0 + z1);
        vec3 center_view = center_vdir * (z_mid * rcp(max(-center_vdir.z, 1e-4)));
        vec3 center_scene = view_to_scene_space(center_view);

        vec3 prev_scene = center_scene + cam_delta;
        vec3 prev_view = (gbufferPreviousModelView * vec4(prev_scene, 1.0)).xyz;
        float prev_lin_z = -prev_view.z;

        if (prev_lin_z > 0.01 && prev_lin_z <= prev_z_far && prev_z_far > 1.0) {
            vec4 prev_clip = gbufferPreviousProjection * vec4(prev_view, 1.0);
            vec2 prev_uv = (prev_clip.xy / max(abs(prev_clip.w), 1e-6)) * 0.5 + 0.5;
            if (clamp01(prev_uv) == prev_uv) {
                float prev_u = froxel_z_to_u(prev_lin_z, rcp(froxel_z_scale(prev_z_far)));
                vec3 prev_scatter, prev_ext;
                froxel_sample_prev_local(
                    prev_bank,
                    vec3(prev_uv, prev_u),
                    prev_scatter,
                    prev_ext
                );

                // Adaptive blend: strong convergence both up close (prevents near
                // froxel dots during walking) and on thick distant slices (>50 m)
                // without resetting temporal history on 1-tap shadow jitter.
                vec2 uv_motion = abs(prev_uv - uv_center) * FROXEL_DIM_F.xy;
                float motion_boost = clamp01(max(uv_motion.x, uv_motion.y) * 0.065);
                float base_alpha = (RTGI_ADAPT_STRENGTH <= 0.0)
                    ? 0.035
                    : (has_nearby_emitters ? 0.035 : 0.06);
                float max_motion_alpha = has_nearby_emitters ? 0.11 : 0.18;
                float alpha = mix(base_alpha, max_motion_alpha, motion_boost);
                // Only accelerate on true large moving-camera shadow shifts (never
                // trip on stationary/slow stochastic shadow jitter in far slices).
                vec3 diff = abs(scatter_per_m - prev_scatter);
                float lum_curr = max_of(scatter_per_m);
                float lum_prev = max_of(prev_scatter);
                if (!has_nearby_emitters
                    && motion_boost > 0.20
                    && max(lum_curr, lum_prev) > 1e-4
                    && max_of(diff) > 1.25 * max(lum_curr, lum_prev)) {
                    alpha = max(alpha, 0.16);
                }

                scatter_per_m = mix(prev_scatter, scatter_per_m, alpha);
                ext_per_m = mix(prev_ext, ext_per_m, alpha);
            }
        }
    }

    froxel_store_local(curr_bank, cell, max0(scatter_per_m), max0(ext_per_m));
}

