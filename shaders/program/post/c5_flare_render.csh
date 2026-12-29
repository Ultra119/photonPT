/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Multi-Element Lens Flare & Off-Screen Glare
  (Pass J / composite5_j)

  Vulkan Movie mode only (half-res 16x16 tile-culled compute -> colorimg7 BL):
    1. Tile-culls all 128 traced 3D Snell ghosts against the 16x16 tile UV bounds
    2. For each overlapping ghost, traverses its 4x4 macro-AABBs and 2x2 quads
       (each quad = 2 non-paraxial triangles) -> exact folded caustics via
       Jacobian intensity A_pupil / max(|det J|, A_min)!
    3. Evaluates razor-sharp analytic N-bladed curved polygonal iris clipping on
       interpolated stop_uv AND exact per-channel Abbe chromatic prism fringes
       via local inverse Jacobian J^-1 * disp_uv!
    4. Renders physical Off-Screen Sun/Moon Veiling Glare: front-element warm /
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

// Smooth analytic N-blade curved polygonal aperture mask in stop coordinates [-1..1]
float eval_iris_stop_mask(vec2 stop_uv, float blades, float curvature) {
    float r = length(stop_uv);
    if (r < 1e-4) {
        return 1.0;
    }
    float r_bound = dof_polygon_bound_r(stop_uv, blades, curvature);
    float r_norm = r / max(r_bound, 1e-4);
    // Soft optical defocus feather on iris blades (organic photographic ghost edge!)
    return 1.0 - smoothstep(0.84, 1.02, r_norm);
}

// Evaluate one non-paraxial triangle (v0, v1, v2) where v.xy = sensor_uv, v.zw = stop_uv,
// and bc0/1/2 = (max_barrel_r, smooth_vertex_caustic).
// Gouraud-interpolated vertex caustic + exact non-overlapping barycentric partition
// eliminates ALL flat-shaded triangle seams and polygonal caustic fold bands!
vec3 eval_caustic_tri(
    vec2 p,
    vec4 v0,
    vec4 v1,
    vec4 v2,
    vec2 bc0,
    vec2 bc1,
    vec2 bc2,
    vec2 disp_uv,
    float blades,
    float curvature,
    bool strict_u
) {
    vec2 e1 = v1.xy - v0.xy;
    vec2 e2 = v2.xy - v0.xy;
    float det = e1.x * e2.y - e1.y * e2.x;
    float abs_det = abs(det);
    if (abs_det < 1e-9) {
        return vec3(0.0);
    }

    vec2 dp = p - v0.xy;
    float inv_det = 1.0 / det;
    float u = (dp.x * e2.y - dp.y * e2.x) * inv_det;
    float v = (e1.x * dp.y - e1.y * dp.x) * inv_det;
    float w = 1.0 - u - v;

    if ((strict_u ? (u <= 0.0) : (u < 0.0)) || v < 0.0 || w < 0.0) {
        return vec3(0.0);
    }

    // Smooth interpolated circular/cat's-eye mechanical barrel & entrance-pupil clip!
    vec2 bc = bc0 * w + bc1 * u + bc2 * v;
    float barrel_r = bc.x;
    float barrel_mask = 1.0 - smoothstep(0.84, 1.00, barrel_r);
    if (barrel_mask <= 1e-4) {
        return vec3(0.0);
    }

    vec2 stop_g = v0.zw * w + v1.zw * u + v2.zw * v;

    // Local inverse Jacobian J^-1 = d(stop_uv) / d(sensor_uv) for exact Abbe RGB dispersion!
    vec2 ds1 = v1.zw - v0.zw;
    vec2 ds2 = v2.zw - v0.zw;
    float du_r = (disp_uv.x * e2.y - disp_uv.y * e2.x) * inv_det;
    float dv_r = (e1.x * disp_uv.y - e1.y * disp_uv.x) * inv_det;
    vec2 dstop_disp = clamp(ds1 * du_r + ds2 * dv_r, vec2(-0.28), vec2(0.28));

    float mr = eval_iris_stop_mask(stop_g + dstop_disp, blades, curvature);
    float mg = eval_iris_stop_mask(stop_g,              blades, curvature);
    float mb = eval_iris_stop_mask(stop_g - dstop_disp, blades, curvature);

    // Smooth Gouraud-interpolated vertex caustic intensity (zero triangle facet jumps!)
    float caustic = bc.y;

    // Subtle photographic ring brightening near the iris/barrel edge
    float r_eff = max(length(stop_g), barrel_r);
    float rim = 0.72 + 0.42 * smoothstep(0.55, 0.90, r_eff);

    return vec3(mr, mg, mb) * (barrel_mask * caustic * rim);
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
    // Uncoated glass scatters substantially more front-element backlight haze
    float coat_nm = clamp(camera_state.eff_coating_nm, 0.0, 650.0);
    float coat_veil = (coat_nm < 10.0) ? 1.55 : 1.0;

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
        // Distance beyond the frame edge: 0 inside frame, grows smoothly outside
        vec2 clamped_uv = clamp(src_uv, vec2(0.0), vec2(1.0));
        float edge_dist = length((src_uv - clamped_uv) * asp_v);

        // Ramp cleanly when celestial body approaches or sits just outside frame edge
        // (avoids duplicating on-screen FFT glare while glowing warmly across the corner!)
        float offscreen_ramp = smoothstep(0.0, 0.14, edge_dist) * (1.0 - smoothstep(0.45, 1.35, edge_dist));
        // Also contribute subtle grazing backlight near the very edge [0..0.14]
        float near_edge = 0.28 * smoothstep(0.32, 0.62, length((src_uv - 0.5) * asp_v)) * (1.0 - smoothstep(0.45, 1.35, edge_dist));
        float active_w = max(offscreen_ramp, near_edge);
        if (active_w <= 1e-4) {
            continue;
        }

        // Aspect-corrected angular distance from current pixel to off-screen Sun/Moon
        float d_src = length((screen_uv - src_uv) * asp_v);

        // Broad front-element grazing-angle scattering veil (inverse-power Mie/Rayleigh glass haze)
        float veil_broad = pow(1.0 + d_src * 1.65, -2.6);
        float veil_tight = pow(1.0 + d_src * 4.20, -3.2);
        float veil = (0.42 * veil_broad + 0.58 * veil_tight) * (0.75 + 0.45 * wide_open);

        // Subtle off-axis front-element chromatic arc around r ~ 0.65..0.95 from off-screen sun
        float arc_r = abs(d_src - 0.78);
        float arc_w = exp(-sqr(arc_r / 0.11)) * 0.22 * offscreen_ramp;
        vec3 arc_tint = vec3(
            exp(-sqr((d_src - 0.81) / 0.09)),
            exp(-sqr((d_src - 0.78) / 0.09)),
            exp(-sqr((d_src - 0.75) / 0.09))
        );

        // Front-element micro-dust ignition near the backlit edge!
        vec3 dirt_glow = vec3(0.0);
        if (dirt_str > 1e-4) {
            vec3 dirt_tex = sqr(textureLod(lens_dirt_tex, screen_uv, 0.0).rgb);
            dirt_glow = dirt_tex * (0.65 * dirt_str * veil_broad);
        }

        // Warm golden backlight tint for Sun (s==0), cool silver-blue for Moon (s==1)
        vec3 base_tint = (s == 0) ? vec3(1.12, 0.96, 0.78) : vec3(0.76, 0.88, 1.18);
        float src_scale = (s == 0) ? 0.022 : 0.018;
        vec3 src_rad = ra.rgb * (vis * active_w * off_str * coat_veil * src_scale);

        total += src_rad * (base_tint * veil + arc_tint * arc_w + dirt_glow);
    }

    // Clamp cleanly to keep HDR safe
    float max_ev = 2.5 / max(exposure, 0.05);
    return min(max0(total), vec3(max_ev));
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

    // Cooperative tile-culling of all 128 traced 3D Snell ghosts (1 thread per ghost)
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

    // 1. Evaluate all overlapping non-paraxial 3D Snell multi-element caustic ghosts
    vec3 ghost_sum = vec3(0.0);
    uint g_cnt = min(s_ghost_count, FLARE_TILE_CAP);

    for (uint i = 0u; i < g_cnt; ++i) {
        uint g_id = s_tile_ghosts[i];
        vec4 ga = lens_flare.ghost_aabb[g_id];
        if (screen_uv.x < ga.x || screen_uv.x > ga.z || screen_uv.y < ga.y || screen_uv.y > ga.w) {
            continue;
        }

        vec4 meta = lens_flare.ghost_meta[g_id];
        vec2 disp_uv = meta.xy;
        vec3 ghost_tint = lens_flare.ghost_tint[g_id].rgb;

        int macro_base = int(g_id) * FLARE_MACRO_BLOCKS;
        int vert_base = int(g_id) * FLARE_GRID_VERTS;

        vec3 g_acc = vec3(0.0);
        for (int mb = 0; mb < FLARE_MACRO_BLOCKS; ++mb) {
            vec4 ma = lens_flare.macro_aabb[macro_base + mb];
            if (ma.z < ma.x || screen_uv.x < ma.x || screen_uv.x > ma.z || screen_uv.y < ma.y || screen_uv.y > ma.w) {
                continue;
            }
            int qx0 = (mb & 3) * 3;
            int qy0 = (mb >> 2) * 3;
            for (int dy = 0; dy < 3; ++dy) {
                int qy = qy0 + dy;
                for (int dx = 0; dx < 3; ++dx) {
                    int qx = qx0 + dx;
                    int i00 = vert_base + qy * FLARE_GRID + qx;
                    vec4 v00 = lens_flare.grid_uv_stop[i00];
                    vec4 v10 = lens_flare.grid_uv_stop[i00 + 1];
                    vec4 v01 = lens_flare.grid_uv_stop[i00 + FLARE_GRID];
                    vec4 v11 = lens_flare.grid_uv_stop[i00 + FLARE_GRID + 1];

                    if (v00.z > 10.0 || v10.z > 10.0 || v01.z > 10.0 || v11.z > 10.0) {
                        continue;
                    }

                    vec2 bc00 = lens_flare.grid_br_caustic[i00];
                    vec2 bc10 = lens_flare.grid_br_caustic[i00 + 1];
                    vec2 bc01 = lens_flare.grid_br_caustic[i00 + FLARE_GRID];
                    vec2 bc11 = lens_flare.grid_br_caustic[i00 + FLARE_GRID + 1];
                    if (min(min(bc00.x, bc10.x), min(bc01.x, bc11.x)) >= 1.02) {
                        continue;
                    }

                    g_acc += eval_caustic_tri(screen_uv, v00, v10, v11, bc00, bc10, bc11, disp_uv, blades, curvature, true);
                    g_acc += eval_caustic_tri(screen_uv, v00, v11, v01, bc00, bc11, bc01, disp_uv, blades, curvature, false);
                }
            }
        }

        ghost_sum += ghost_tint * g_acc;
    }

    // 2. Add physical Off-Screen Sun/Moon Veiling Glare + front-element dust glow
    vec3 offscreen = eval_offscreen_veiling_glare(screen_uv, exposure);

    vec3 out_rgb = min(max0(ghost_sum + offscreen), vec3(60000.0));
    if (any(isnan(out_rgb)) || any(isinf(out_rgb))) {
        out_rgb = vec3(0.0);
    }
    imageStore(colorimg7, hpos, vec4(out_rgb, 1.0));
}
