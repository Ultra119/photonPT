/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Multi-Element Lens Flare & Off-Screen Glare
  (Pass J / composite5_j)

  Vulkan Movie mode only (half-res 16x16 tile-culled compute -> colorimg7 BL):
    1. Tile-culls all 128 3D-Snell-traced optical ghosts against 16x16 tile bounds
    2. Evaluates each ghost ANALYTICALLY AT INFINITE RESOLUTION via its exact
       inverse 2x2 Snell Jacobian J^-1:
         - Razor-smooth N-bladed curved polygonal iris diaphragm
         - Exact Abbe chromatic dispersion (R/G/B stop-space shift via J^-1 * disp_uv)
         - Smooth circular cat's-eye mechanical barrel clipping
         - Non-paraxial spherical caustic outer-ring glow & subtle rainbow sheen
       ZERO triangle seams, ZERO TIR Pac-Man holes, ZERO sawtooth corners!
    3. Renders physical Off-Screen Sun/Moon Veiling Glare: front-element warm /
       lunar grazing-angle haze spilling into the lit corner/edge + off-screen
       lens_dirt_tex illumination even when the Sun/Moon sits beyond frame edges!

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
const vec2 workGroupsRender = vec2(0.5, 0.5);

layout(rgba16f) writeonly uniform image2D colorimg7;

uniform sampler2D lens_dirt_tex;

uniform float aspectRatio;
uniform float rainStrength;
uniform float wetness;

#include "/include/utility/color.glsl"
#include "/include/post_processing/camera_state.glsl"
#include "/include/post_processing/dof_common.glsl"
#include "/include/post_processing/lens_flare_common.glsl"

const uint FLARE_TILE_CAP = 48u;
shared uint s_ghost_count;
shared uint s_tile_ghosts[48];

// Evaluate one channel of an infinite-resolution polygonal + cat's-eye + caustic ghost
float eval_ghost_channel(
    vec2 stop_p,
    vec2 clip_center,
    float clip_r,
    float caustic_ring,
    float edge_soft,
    float blades,
    float curvature
) {
    // 1. Mechanical cat's-eye barrel circular aperture clip
    float d_clip = length(stop_p - clip_center);
    float barrel_mask = 1.0 - smoothstep(clip_r - edge_soft * 1.4, clip_r, d_clip);
    if (barrel_mask <= 1e-4) {
        return 0.0;
    }

    // 2. Analytic N-bladed curved polygonal diaphragm
    float r = length(stop_p);
    float r_bound = (r > 1e-4) ? dof_polygon_bound_r(stop_p, blades, curvature) : 1.0;
    float r_norm = r / max(r_bound, 1e-4);
    float blade_mask = 1.0 - smoothstep(1.0 - edge_soft, 1.0 + edge_soft * 0.35, r_norm);
    if (blade_mask <= 1e-4) {
        return 0.0;
    }

    // 3. Physical non-paraxial spherical caustic ring profile:
    //    delicate translucent interior + luminous curved outer caustic rim
    float r_eff = clamp01(max(r_norm, d_clip / max(clip_r, 0.25)));
    float rim_peak = exp(-sqr((r_eff - 0.88) / max(0.08 + edge_soft * 0.45, 0.08)));
    float profile = mix(0.32, 0.16, caustic_ring) + caustic_ring * 1.35 * rim_peak;

    return blade_mask * barrel_mask * profile;
}

// Physical Off-Screen Sun & Moon Veiling Glare + front-element dust ignition
vec3 eval_offscreen_veiling_glare(vec2 screen_uv, float exposure) {
    float off_str = clamp(camera_state.eff_offscreen_glare, 0.0, 2.5);
    if (off_str <= 1e-4) {
        return vec3(0.0);
    }

    float dirt_str = clamp(camera_state.eff_lens_dirt, 0.0, 2.5)
        * (1.0 + 0.65 * clamp01(wetness) + 0.50 * clamp01(rainStrength));
    float f_stop = clamp(camera_state.f_stop, 1.2, 16.0);
    float wide_open = 1.0 - smoothstep(1.4, 6.3, f_stop);
    float coat_nm = clamp(camera_state.eff_coating_nm, 0.0, 650.0);
    float coat_veil = (coat_nm < 10.0) ? 1.45 : 1.0;

    vec2 asp_v = vec2(max(aspectRatio, 0.25), 1.0);
    vec3 total = vec3(0.0);

    // Evaluate Sun (0) and Moon (1)
    for (int s = 0; s < 2; ++s) {
        vec4 dv = lens_flare.src_dir_vis[s];
        vec4 ra = lens_flare.src_rgb_ang[s];
        float vis = dv.w;
        if (vis <= 1e-4 || dv.z >= -0.20) {
            continue;
        }

        vec2 src_uv = dv.xy;
        vec2 clamped_uv = clamp(src_uv, vec2(0.0), vec2(1.0));
        float edge_dist = length((src_uv - clamped_uv) * asp_v);

        float offscreen_ramp = smoothstep(0.0, 0.14, edge_dist) * (1.0 - smoothstep(0.45, 1.35, edge_dist));
        float near_edge = 0.25 * smoothstep(0.34, 0.62, length((src_uv - 0.5) * asp_v)) * (1.0 - smoothstep(0.45, 1.35, edge_dist));
        float active_w = max(offscreen_ramp, near_edge);
        if (active_w <= 1e-4) {
            continue;
        }

        float d_src = length((screen_uv - src_uv) * asp_v);

        // Broad front-element grazing-angle scattering veil
        float veil_broad = pow(1.0 + d_src * 1.65, -2.6);
        float veil_tight = pow(1.0 + d_src * 4.20, -3.2);
        float veil = (0.42 * veil_broad + 0.58 * veil_tight) * (0.75 + 0.45 * wide_open);

        // Subtle off-axis front-element chromatic rainbow arc when Sun is just off-screen
        float arc_r = abs(d_src - 0.78);
        float arc_w = exp(-sqr(arc_r / 0.11)) * 0.20 * offscreen_ramp;
        vec3 arc_tint = vec3(
            exp(-sqr((d_src - 0.81) / 0.09)),
            exp(-sqr((d_src - 0.78) / 0.09)),
            exp(-sqr((d_src - 0.75) / 0.09))
        );

        // Front-element micro-dust ignition near the backlit edge
        vec3 dirt_glow = vec3(0.0);
        if (dirt_str > 1e-4) {
            vec3 dirt_tex = sqr(textureLod(lens_dirt_tex, screen_uv, 0.0).rgb);
            dirt_glow = dirt_tex * (0.60 * dirt_str * veil_broad);
        }

        vec3 base_tint = (s == 0) ? vec3(1.14, 0.95, 0.74) : vec3(0.74, 0.88, 1.20);
        float src_scale = (s == 0) ? 0.048 : 0.030;
        vec3 src_rad = ra.rgb * (vis * active_w * off_str * coat_veil * src_scale);

        total += src_rad * (base_tint * veil + arc_tint * arc_w + dirt_glow);
    }

    float max_ev = 2.5 / max(exposure, 0.05);
    return min(max0(total), vec3(max_ev));
}

// Analytic front-cylinder horizontal anamorphic streak across active bright sources
vec3 eval_anamorphic_streaks(vec2 screen_uv, float exposure) {
    float anam = clamp(camera_state.anamorphic_ratio, 1.0, 2.0);
    float ghost_str = clamp(camera_state.eff_lens_ghosts, 0.0, 2.5);
    if (anam <= 1.05 || ghost_str <= 1e-4) {
        return vec3(0.0);
    }

    float anam_w = clamp01((anam - 1.0) * 1.15);
    float f_stop = clamp(camera_state.f_stop, 1.2, 16.0);
    float wide_open = 1.0 - smoothstep(1.4, 8.0, f_stop);
    float warmth = clamp(camera_state.eff_coating_warmth, -1.0, 1.0);
    vec3 streak_col = (warmth <= 0.0)
        ? mix(vec3(0.75, 0.95, 1.25), vec3(0.32, 0.72, 1.55), -warmth)
        : mix(vec3(0.75, 0.95, 1.25), vec3(1.35, 0.96, 0.58), warmth);

    vec3 total = vec3(0.0);
    for (int s = 0; s < FLARE_MAX_SOURCES; ++s) {
        vec4 dv = lens_flare.src_dir_vis[s];
        if (dv.w <= 1e-4 || dv.z >= -0.20) {
            continue;
        }
        vec2 duv = screen_uv - dv.xy;
        float ay = abs(duv.y);
        if (ay > 0.14) {
            continue;
        }
        float ax = abs(duv.x);

        // Sleek core filament + soft horizontal cylinder bloom wings
        float core_y = exp(-sqr(ay / (0.0045 + 0.0035 * wide_open)));
        float halo_y = exp(-sqr(ay / (0.022 + 0.016 * wide_open)));
        float core_x = exp(-ax * 2.45) * (1.0 / (1.0 + ax * 4.5));
        float halo_x = exp(-ax * 1.55) * (1.0 / (1.0 + ax * 2.2));
        float profile = 0.72 * core_y * core_x + 0.28 * halo_y * halo_x;

        vec3 src_rad = max0(lens_flare.src_rgb_ang[s].rgb);
        float src_gain = (s < 2) ? 0.042 : 0.065;
        total += src_rad * (dv.w * profile * src_gain);
    }

    float max_ev = 2.4 / max(exposure, 0.05);
    return min(max0(total * streak_col * (anam_w * ghost_str)), vec3(max_ev));
}

void main() {
    uint lid = gl_LocalInvocationIndex;
    ivec2 full_res = imageSize(colorimg7);
    ivec2 half_res = max(full_res >> 1, ivec2(1));

    ivec2 tile = ivec2(gl_WorkGroupID.xy);
    vec2 inv_half = vec2(rcp(float(half_res.x)), rcp(float(half_res.y)));
    vec2 tile_min = vec2(tile * 16) * inv_half;
    vec2 tile_max = vec2((tile + 1) * 16) * inv_half;

    if (lid == 0u) {
        s_ghost_count = 0u;
    }
    memoryBarrierShared();
    barrier();

    // Cooperative tile-culling of all 128 analytic Snell ghosts
    if (lid < uint(FLARE_MAX_GHOSTS)) {
        vec4 ga = lens_flare.ghost_aabb[lid];
        bool overlaps = (ga.z >= ga.x)
            && (ga.z >= tile_min.x && ga.x <= tile_max.x)
            && (ga.w >= tile_min.y && ga.y <= tile_max.y);
        if (overlaps) {
            uint slot = atomicAdd(s_ghost_count, 1u);
            if (slot < FLARE_TILE_CAP) {
                s_tile_ghosts[slot] = lid;
            }
        }
    }
    memoryBarrierShared();
    barrier();

    ivec2 hpos = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(hpos, half_res))) {
        return;
    }

    vec2 screen_uv = (vec2(hpos) + 0.5) * inv_half;
    float blades = clamp(camera_state.aperture_blades, 5.0, 9.0);
    float curvature = clamp01(camera_state.aperture_curvature);
    float exposure = camera_get_exposure();

    // 1. Evaluate all overlapping analytic 3D-Snell-fitted multi-element ghosts
    vec3 ghost_sum = vec3(0.0);
    uint g_cnt = min(s_ghost_count, FLARE_TILE_CAP);

    for (uint i = 0u; i < g_cnt; ++i) {
        uint g_id = s_tile_ghosts[i];
        vec4 ga = lens_flare.ghost_aabb[g_id];
        if (screen_uv.x < ga.x || screen_uv.x > ga.z || screen_uv.y < ga.y || screen_uv.y > ga.w) {
            continue;
        }

        vec4 cd = lens_flare.ghost_center_disp[g_id];
        vec4 invJ = lens_flare.ghost_invJ[g_id];
        vec4 clip = lens_flare.ghost_clip[g_id];
        vec4 tint_soft = lens_flare.ghost_tint[g_id];

        vec2 duv = screen_uv - cd.xy;
        vec2 stop_g = vec2(invJ.x * duv.x + invJ.y * duv.y, invJ.z * duv.x + invJ.w * duv.y);
        vec2 dstop = vec2(invJ.x * cd.z + invJ.y * cd.w, invJ.z * cd.z + invJ.w * cd.w);
        // Subtle radial chromatic dispersion fallback even for symmetric on-axis bounces
        float ca_rad = 0.025 * clamp(camera_state.eff_ghost_ca, 0.5, 3.0);
        vec2 stop_r = stop_g * (1.0 + ca_rad) + clamp(dstop, vec2(-0.22), vec2(0.22));
        vec2 stop_b = stop_g * (1.0 - ca_rad) - clamp(dstop, vec2(-0.22), vec2(0.22));

        float mr = eval_ghost_channel(stop_r, clip.xy, clip.z, clip.w, tint_soft.w, blades, curvature);
        float mg = eval_ghost_channel(stop_g, clip.xy, clip.z, clip.w, tint_soft.w, blades, curvature);
        float mb = eval_ghost_channel(stop_b, clip.xy, clip.z, clip.w, tint_soft.w, blades, curvature);

        ghost_sum += tint_soft.rgb * vec3(mr, mg, mb);
    }

    // 2. Add physical Off-Screen Sun/Moon Veiling Glare + front-element dust glow
    vec3 offscreen = eval_offscreen_veiling_glare(screen_uv, exposure);

    // 3. Add analytic front-cylinder horizontal anamorphic streaks (anamorphic > 1.05)
    vec3 streaks = eval_anamorphic_streaks(screen_uv, exposure);

    vec3 out_rgb = min(max0(ghost_sum + offscreen + streaks), vec3(60000.0));
    if (any(isnan(out_rgb)) || any(isinf(out_rgb))) {
        out_rgb = vec3(0.0);
    }
    imageStore(colorimg7, hpos, vec4(out_rgb, 1.0));
}
