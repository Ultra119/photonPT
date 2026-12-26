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
#include "/include/sky/projection.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/phase_functions.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/space_conversion.glsl"

#if defined WORLD_OVERWORLD
#include "/include/fog/overworld/constants.glsl"
#include "/include/fog/overworld/lighting.glsl"
#include "/include/fog/overworld/parameters.glsl"
#include "/include/weather/fog.glsl"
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
// emitters, glass/water, non-cube shapes, and leaves so forests stay natural).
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
    return !is_translucent && shape == VOXEL_SHAPE_CUBE && block_id != 5u;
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
        return 1.0;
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
        return mix(0.05, 0.35, opaque_shadow);
    }

    // 1. Zenith roof probe (5 stratified jittered taps up to +48 blocks)
    float zenith_open = 1.0;
    float jz = stbn.w;
    if (froxel_is_opaque_terrain_voxel(vc + ivec3(0, int(1.5 + 2.0 * jz), 0))
        || froxel_is_opaque_terrain_voxel(vc + ivec3(0, int(4.5 + 3.5 * jz), 0))
        || froxel_is_opaque_terrain_voxel(vc + ivec3(0, int(10.0 + 6.0 * jz), 0))
        || froxel_is_opaque_terrain_voxel(vc + ivec3(0, int(18.0 + 10.0 * jz), 0))
        || froxel_is_opaque_terrain_voxel(vc + ivec3(0, int(30.0 + 18.0 * jz), 0))) {
        zenith_open = 0.0;
    }

    // 2. Two opposite 45-deg sky-cone probes rotated by STBN azimuth (3 taps each)
    float angle = stbn.x * pi;
    vec2 horiz = vec2(cos(angle), sin(angle));
    float side_a = 1.0;
    float side_b = 1.0;

    float r0 = 2.0 + 1.5 * stbn.y;
    float r1 = 5.5 + 3.0 * stbn.z;
    float r2 = 12.0 + 6.0 * stbn.w;

    vec3 d0 = vec3(horiz.x * r0, r0, horiz.y * r0);
    vec3 d1 = vec3(horiz.x * r1, r1, horiz.y * r1);
    vec3 d2 = vec3(horiz.x * r2, r2, horiz.y * r2);

    if (froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + d0)))
        || froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + d1)))
        || froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + d2)))) {
        side_a = 0.0;
    }
    if (froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + vec3(-d0.x, d0.y, -d0.z))))
        || froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + vec3(-d1.x, d1.y, -d1.z))))
        || froxel_is_opaque_terrain_voxel(ivec3(floor(vpos + vec3(-d2.x, d2.y, -d2.z))))) {
        side_b = 0.0;
    }

    // Weight by hemisphere solid angle (~88% comes from 30..60 deg, ~12% from zenith)
    float vis = 0.12 * zenith_open + 0.44 * (side_a + side_b);
    return vis * vis;
}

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

#if defined WORLD_OVERWORLD
vec2 froxel_overworld_avg_density(
    float y0,
    float y1,
    vec3 world_pos,
    OverworldFogParameters fog_params
) {
    vec2 mul = -rcp(fog_params.falloff_half_life);
    vec2 add = -mul * fog_params.falloff_start;
    vec2 H = fog_params.falloff_half_life * rcp(log(2.0));

    float y_lo = min(y0, y1);
    float y_hi = max(y0, y1);
    float dy = y_hi - y_lo;

    vec2 avg_density;
    if (dy < 1e-4) {
        avg_density = exp2(min(0.5 * (y0 + y1) * mul + add, 0.0));
    } else {
        vec2 below = clamp(fog_params.falloff_start - y_lo, 0.0, dy);
        vec2 ya = max(vec2(y_lo), fog_params.falloff_start);
        vec2 yb = max(vec2(y_hi), fog_params.falloff_start);
        vec2 above = (exp2(ya * mul + add) - exp2(yb * mul + add)) * H;
        avg_density = clamp((below + above) * rcp(dy), vec2(0.0), vec2(1.0));
    }

    // Fade outdoor air fog cleanly at sea level so underground caves (y < SEA_LEVEL)
    // never fill with sea-level atmospheric haze regardless of camera position.
    float sea_fade = 0.5 * (
        linear_step(SEA_LEVEL - 2.0, SEA_LEVEL + 6.0, y0)
        + linear_step(SEA_LEVEL - 2.0, SEA_LEVEL + 6.0, y1)
    );
    avg_density *= sea_fade;

#ifdef AIR_FOG_CLOUDY_NOISE
    const vec3 wind = 0.0003 * vec3(1.0, 0.0, 0.7);
    float noise = texture(
        noisetex,
        0.001 * world_pos.xz + wind.xz * frameTimeCounter
    ).w;
    // Keep rain/storm mist continuous instead of patchy gaps
    float noise_mod = mix(4.0 * sqr(noise), 0.75 + 0.50 * noise, rainStrength);
    avg_density.y *= noise_mod;
#endif

    return avg_density * (0.5 * OVERWORLD_FOG_INTENSITY);
}

vec2 froxel_overworld_sun_airmass(
    float y,
    float mu_light,
    OverworldFogParameters fog_params
) {
    vec2 H = fog_params.falloff_half_life * rcp(log(2.0));
    vec2 below = max0(fog_params.falloff_start - y);
    vec2 above = max0(y - fog_params.falloff_start);
    vec2 col = (below + H * exp2(-above * rcp(fog_params.falloff_half_life)))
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

// Trilinear sample from previous frame's local history bank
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

    vec3 s000, e000, s100, e100, s010, e010, s110, e110;
    froxel_load_local(prev_bank_offset, ivec3(x01.x, y01.x, z01.x), s000, e000);
    froxel_load_local(prev_bank_offset, ivec3(x01.y, y01.x, z01.x), s100, e100);
    froxel_load_local(prev_bank_offset, ivec3(x01.x, y01.y, z01.x), s010, e010);
    froxel_load_local(prev_bank_offset, ivec3(x01.y, y01.y, z01.x), s110, e110);

    vec3 s001, e001, s101, e101, s011, e011, s111, e111;
    froxel_load_local(prev_bank_offset, ivec3(x01.x, y01.x, z01.y), s001, e001);
    froxel_load_local(prev_bank_offset, ivec3(x01.y, y01.x, z01.y), s101, e101);
    froxel_load_local(prev_bank_offset, ivec3(x01.x, y01.y, z01.y), s011, e011);
    froxel_load_local(prev_bank_offset, ivec3(x01.y, y01.y, z01.y), s111, e111);

    vec3 sx0 = mix(mix(s000, s100, f.x), mix(s010, s110, f.x), f.y);
    vec3 sx1 = mix(mix(s001, s101, f.x), mix(s011, s111, f.x), f.y);
    vec3 ex0 = mix(mix(e000, e100, f.x), mix(e010, e110, f.x), f.y);
    vec3 ex1 = mix(mix(e001, e101, f.x), mix(e011, e111, f.x), f.y);

    out_scatter = mix(sx0, sx1, f.z);
    out_ext = mix(ex0, ex1, f.z);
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

    vec3 light_color = texelFetch(colortex4, ivec2(191, 0), 0).rgb;
#if defined WORLD_OVERWORLD
    vec3 ambient_color = (isEyeInWater == 1)
        ? texelFetch(colortex4, ivec2(191, 2), 0).rgb * pi
        : texelFetch(colortex4, ivec2(191, 1), 0).rgb;
#else
    vec3 ambient_color = texelFetch(colortex4, ivec2(191, 1), 0).rgb;
#endif

    bool inside_solid = froxel_inside_solid_voxel(scene_pos);

    vec3 scatter_per_m = vec3(0.0);
    vec3 ext_per_m = vec3(0.0);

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
        scatter_per_m += froxel_held_light_scattering(
            scene_pos, world_dir, max_of(scattering_coeff), inside_solid
        );
    } else if (isEyeInWater == 0) {
#if defined WORLD_OVERWORLD
        // ---- Overworld Air Volumetric Fog + Light Volumetric Cave Fog ----
        OverworldFogParameters fog_params = get_fog_parameters(get_weather());
        float cloud_base_y = SEA_LEVEL + CLOUDS_VOLUMETRIC_ALTITUDE * rcp(CLOUDS_SCALE);
        float volume_top = max(air_fog_volume_top, cloud_base_y + 24.0);

        float y0 = world_start.y + world_dir.y * d0;
        float y1 = world_start.y + world_dir.y * d1;
        float y_mid = 0.5 * (y0 + y1);

        if (max(y0, y1) >= SEA_LEVEL - 2.0 && min(y0, y1) <= volume_top) {
            vec2 density = froxel_overworld_avg_density(y0, y1, world_pos, fog_params);

            vec3 shadow_pos = project_ortho(
                shadowProjection,
                transform(shadowModelView, scene_pos)
            );
            vec3 shadow_screen_pos = distort_shadow_space(shadow_pos) * 0.5 + 0.5;
            bool in_shadow_map = clamp01(shadow_screen_pos) == shadow_screen_pos;
            float opaque_shadow = inside_solid
                ? 0.0
                : (in_shadow_map ? texture(shadowtex1, shadow_screen_pos) : 1.0);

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

#ifdef CLOUD_SHADOWS
            float step_cloud_shadow = get_cloud_shadows_fast(colortex8, scene_pos);
#else
            const float step_cloud_shadow = 1.0;
#endif

            vec2 sun_am = froxel_overworld_sun_airmass(y_mid, light_dir.y, fog_params);
            vec3 sun_fog_trans = exp(
                -0.75 * (fog_params.rayleigh_scattering_coeff * sun_am.x
                         + fog_params.mie_extinction_coeff * sun_am.y)
            );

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

            vec3 rayleigh_s = fog_params.rayleigh_scattering_coeff * density.x;
            vec3 mie_s = fog_params.mie_scattering_coeff * density.y;

            // Purely world-space 3D sky-hemisphere visibility (zero camera-position
            // eye_skylight / biome_cave dependence so fog never pulses as you walk).
            float voxel_sky_vis = 1.0;
            if (!inside_solid && y_mid <= SEA_LEVEL + 160.0) {
                voxel_sky_vis = froxel_voxel_sky_visibility(scene_pos, stbn, opaque_shadow);
            }

            float sky_vis = inside_solid ? 0.0 : voxel_sky_vis;
            float enclosed_atten = clamp01(max(voxel_sky_vis, opaque_shadow));
            float air_ext_scale = mix(0.10, 1.0, enclosed_atten);

            vec3 sun_term = (rayleigh_s * rayleigh_ms_phase + mie_s * mie_ms_phase)
                * light_color * shadow * step_cloud_shadow * sun_fog_trans;
            float sky_ms_gain = mix(2.0, 3.4, rainStrength);
            vec3 sky_term = (rayleigh_s + mie_s) * (sky_ms_gain * isotropic_phase)
                * air_fog_ambient_color() * sky_vis;

            vec3 air_scatter = sun_term + sky_term;

#ifdef CLOUD_SHADOWS
            float sunset_shaft = linear_step(0.0, 0.9, exp(-110.0 * sqr(sun_dir.y - 0.05)))
                * smoothstep(-0.01, 0.03, sun_dir.y);
            float humid_shaft = clamp01(0.60 * wetness + 0.35 * rainStrength);
            float shaft_amount = clamp01(
                max(sunset_shaft, humid_shaft) + 0.35 * sunset_shaft * humid_shaft
            ) * (1.0 - 0.65 * rainStrength) * smoothstep(0.005, 0.03, light_dir.y);
            if (shaft_amount > eps && !inside_solid) {
                float shaft_alt = linear_step(SEA_LEVEL + 24.0, SEA_LEVEL + 80.0, y_mid)
                    * (1.0 - smoothstep(cloud_base_y - 48.0, cloud_base_y, y_mid));
                float shaft_dist = smoothstep(48.0, 200.0, d_sample)
                    * exp(-0.0006 * d_sample);
                float shaft_phase = min(henyey_greenstein_phase(LoV, 0.84), 3.0);
                float shaft_coeff = 0.000030 * shaft_amount * OVERWORLD_FOG_INTENSITY
                    * AIR_FOG_MIE_INTENSITY;
                air_scatter += shadow * step_cloud_shadow * sun_fog_trans
                    * (shaft_alt * shaft_dist * shaft_coeff * shaft_phase) * light_color;
            }
#endif

            float evening_glow = 0.75 * (1.0 - rainStrength)
                * linear_step(0.05, 1.0, exp(-300.0 * sqr(sun_dir.y + 0.02)));
            air_scatter *= (1.0 + evening_glow) * clamp01(1.0 - blindness - darknessFactor);

            ext_per_m += (fog_params.rayleigh_scattering_coeff * density.x
                + fog_params.mie_extinction_coeff * density.y) * air_ext_scale;
            scatter_per_m += air_scatter;
        }

        // Subtle held-light volumetric haze (indoor caves use simple common_fog)
        scatter_per_m += froxel_held_light_scattering(
            scene_pos,
            world_dir,
            max_of(ext_per_m) + 0.004 * biome_cave,
            inside_solid
        );

#elif defined WORLD_NETHER
        // ---- Nether Light Volumetric Fog (softer than legacy common_fog + subtle 3D wisps) ----
        float worley = texture(
            colortex0,
            0.015 * world_pos + vec3(0.004, -0.007, 0.003) * frameTimeCounter
        ).r;
        float height_mod = mix(0.80, 1.15, smoothstep(96.0, 28.0, world_pos.y));
        float nether_ext = 0.0055 * NETHER_FOG_INTENSITY * height_mod * (0.82 + 0.36 * worley);

        ext_per_m = vec3(nether_ext);
        scatter_per_m = ambient_color * (nether_ext * 0.82)
            * clamp01(1.0 - blindness - darknessFactor);

        // Subtle held-light glow in Nether haze
        scatter_per_m += froxel_held_light_scattering(
            scene_pos, world_dir, nether_ext, inside_solid
        );

#elif defined WORLD_END
        // ---- End Volumetric Fog (exact parity with end_fog_vl.glsl) ----
        const vec3 end_color = from_srgb(vec3(0.75, 0.33, 1.00));
        const float density_scale = 0.01;
        const vec3 absorption_coeff = exp2(-end_color) * density_scale;
        const vec3 scattering_coeff = vec3(1.0) * density_scale;
        const vec3 extinction_coeff = absorption_coeff + scattering_coeff;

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
        }

        scatter_per_m += froxel_held_light_scattering(
            scene_pos, world_dir, max_of(ext_per_m) + 0.003, inside_solid
        );
#endif
    }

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

                // Adaptive blend: smooth stationary convergence, snappy on fast turns/motion
                vec2 uv_motion = abs(prev_uv - uv_center) * FROXEL_DIM_F.xy;
                float motion_boost = clamp01(max(uv_motion.x, uv_motion.y) * 0.12);
                float base_alpha = (RTGI_ADAPT_STRENGTH <= 0.0) ? 0.04 : 0.08;
                float alpha = mix(base_alpha, 0.28, motion_boost);
                // Faster adaptation on sudden large shadow transitions
                vec3 diff = abs(scatter_per_m - prev_scatter);
                float lum_curr = max_of(scatter_per_m);
                float lum_prev = max_of(prev_scatter);
                if (max(lum_curr, lum_prev) > 1e-5
                    && max_of(diff) > 0.6 * max(lum_curr, lum_prev)) {
                    alpha = max(alpha, 0.22);
                }

                scatter_per_m = mix(prev_scatter, scatter_per_m, alpha);
                ext_per_m = mix(prev_ext, ext_per_m, alpha);
            }
        }
    }

    froxel_store_local(curr_bank, cell, max0(scatter_per_m), max0(ext_per_m));
}
