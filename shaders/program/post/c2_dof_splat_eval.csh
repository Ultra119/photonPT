/*
--------------------------------------------------------------------------------

  Photon Shader — Hybrid Highlight Bokeh Splatting (Pass D / composite2_d)

  Vulkan Movie mode only:
  Full-resolution 16x16 tile-evaluated analytic bokeh scatter into colorimg7:
    - Cooperatively loads up to 64 sprites/tile into 2 KB shared LDS (zero
      redundant SSBO traffic across the 256 pixels of the tile!)
    - Self-clears tile_counts[tile_idx] and sprite_count for the next frame
    - Evaluates razor-crisp N-bladed polygonal iris + anamorphic squeeze +
      Petzval Swirly Bokeh + mechanical Cat's-Eye + sign-flipping Spherical
      Aberration (creamy core vs soap-bubble ring) + LoCA chromatic rims +
      asymmetric Comatic Aberration wings
    - Respects sharp foreground silhouette occlusion (far torches never bleed
      over in-focus foreground pillars/trees/hand)
    - Conserves 100% photometric flux (rgb_excess / disc_area_px)

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
const vec2 workGroupsRender = vec2(1.0, 1.0);

layout(rgba16f) writeonly uniform image2D colorimg7;

uniform sampler2D depthtex0;

uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform float aspectRatio;
uniform float near;
uniform float far;
uniform vec2 taa_offset;

#include "/include/utility/space_conversion.glsl"
#include "/include/post_processing/camera_state.glsl"
#include "/include/post_processing/dof_common.glsl"
#define BOKEH_SPLAT_RW
#include "/include/post_processing/bokeh_splat_common.glsl"

shared uint s_tile_count;
shared vec4 s_pos_coc_z[64];
shared vec4 s_rgb_meta[64];

void main() {
    uint lid = gl_LocalInvocationIndex;
    ivec2 full_res = imageSize(colorimg7);
    ivec2 act_res = max(ivec2(round(vec2(full_res) * taau_render_scale)), ivec2(2));
    int tiles_x = clamp((act_res.x + 15) >> 4, 1, BOKEH_MAX_TILES_X);
    int tiles_y = clamp((act_res.y + 15) >> 4, 1, BOKEH_MAX_TILES_Y);

    ivec2 tile = ivec2(gl_WorkGroupID.xy);
    bool valid_tile = (tile.x < tiles_x) && (tile.y < tiles_y);
    int tile_idx = tile.y * tiles_x + tile.x;

    if (lid == 0u) {
        if (valid_tile && tile_idx < BOKEH_MAX_TILES) {
            uint raw_cnt = bokeh_splat.tile_counts[tile_idx];
            s_tile_count = min(raw_cnt, BOKEH_TILE_CAP);
            bokeh_splat.tile_counts[tile_idx] = 0u;
        } else {
            s_tile_count = 0u;
        }
        if (tile.x == 0 && tile.y == 0) {
            bokeh_splat.sprite_count = 0u;
        }
    }
    memoryBarrierShared();
    barrier();

    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    bool in_bounds = all(lessThan(texel, full_res));

    uint count = s_tile_count;
    if (count == 0u) {
        if (in_bounds) {
            imageStore(colorimg7, texel, vec4(0.0));
        }
        return;
    }

    // Cooperatively load tile's sprites into shared LDS (1 thread per sprite)
    if (lid < count) {
        uint s_idx = bokeh_splat.tile_sprites[uint(tile_idx) * BOKEH_TILE_CAP + lid];
        s_pos_coc_z[lid] = bokeh_splat.sprite_pos_coc_z[s_idx];
        s_rgb_meta[lid]  = bokeh_splat.sprite_rgb_meta[s_idx];
    }
    memoryBarrierShared();
    barrier();

    if (!in_bounds || any(greaterThanEqual(texel, act_res))) {
        if (in_bounds) {
            imageStore(colorimg7, texel, vec4(0.0));
        }
        return;
    }

    vec2 pix_uv = (vec2(texel) + 0.5) / vec2(act_res);
    bool is_sky;
    float pix_z = dof_linear_depth_m(depthtex0, texel, pix_uv, is_sky);
    float pix_coc = dof_signed_coc_uv_at(pix_z, pix_uv);

    float f_stop = clamp(camera_state.f_stop, 1.0, 22.0);
    float blades = clamp(camera_state.aperture_blades, 5.0, 9.0);
    float curvature = clamp01(camera_state.aperture_curvature);
    float anamorphic = clamp(camera_state.anamorphic_ratio, 1.0, 2.0);
    float catseye_str = clamp01(camera_state.eff_catseye);
    float loca_str = clamp01(camera_state.eff_loca);
    float sa_profile = clamp(camera_state.eff_sa_profile, -1.0, 1.0);
    float swirl_str = clamp01(camera_state.eff_swirly_bokeh);
    float coma_str = clamp01(camera_state.eff_coma);

    float wide_open = 1.0 - smoothstep(1.4, 5.6, f_stop);
    float act_h = float(max(act_res.y, 1));
    float asp = max(aspectRatio, 0.25);

    vec3 splat_far = vec3(0.0);
    vec3 splat_near = vec3(0.0);

    for (uint k = 0u; k < count; ++k) {
        vec4 pcz = s_pos_coc_z[k];
        vec2 s_uv = pcz.xy;
        float s_coc = pcz.z;
        float s_z = pcz.w;
        float abs_coc = abs(s_coc);

        vec2 duv = pix_uv - s_uv;
        vec2 p_raw = vec2(duv.x * asp, duv.y) / max(abs_coc, 1e-5);
        // Fast bounding-sphere reject before any trig
        if (dot(p_raw, p_raw) > 2.8) {
            continue;
        }

        // Foreground silhouette occlusion: far bokeh must NOT bleed over sharp closer objects
        float occ = 1.0;
        if (s_coc > 0.0 && pix_z < s_z * 0.88) {
            occ = smoothstep(0.12 * s_coc, 0.72 * s_coc, max0(pix_coc));
            if (occ <= 1e-4) {
                continue;
            }
        }

        // Inverse Swirly Bokeh warp -> exact match to gather bokeh orientation
        vec2 p = dof_unwarp_swirly(p_raw, s_uv, f_stop, swirl_str);

        // Asymmetric Comatic Aberration ("seagull / comet" flare wings toward corners)
        if (coma_str > 1e-4 && wide_open > 1e-4) {
            vec2 scr_d = (s_uv - 0.5) * 2.0;
            float r_scr = length(scr_d);
            if (r_scr > 0.15) {
                vec2 r_hat = scr_d / r_scr;
                vec2 t_hat = vec2(-r_hat.y, r_hat.x);
                float pr = dot(p, r_hat);
                float pt = dot(p, t_hat);
                float c_amt = coma_str * wide_open * smoothstep(0.15, 1.30, r_scr) * 0.34;
                // Classic coma bends outer wings radially outward from the bright core
                pr -= c_amt * (0.25 + 0.60 * min(pt * pt, 1.4));
                p = r_hat * pr + t_hat * pt;
            }
        }

        // Inverse anamorphic squeeze (stretches horizontal back to circular pupil space)
        p.x *= anamorphic;

        float r = length(p);
        float r_bound = (r > 1e-5) ? dof_polygon_bound_r(p, blades, curvature) : 1.0;
        float r_norm = r / max(r_bound, 1e-4);

        float r_px = abs_coc * act_h;
        float aa = max(1.15 / max(r_px, 1.0), 0.014);
        float mask = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, r_norm);
        if (mask <= 1e-4) {
            continue;
        }

        // Mechanical cat's-eye corner clipping in normalized pupil coordinates
        vec2 unit_p = p / max(r_bound, 1e-4);
        float w_cat = dof_catseye_weight(unit_p, s_uv, f_stop, catseye_str);
        if (w_cat <= 1e-4) {
            continue;
        }

        // Sign-flipping Spherical Aberration profile (creamy core vs soap-bubble ring)
        // + subtle concentric optical onion-ring micro-texture on sharp bokeh discs
        float w_sa = dof_sa_weight(r_norm, s_coc, sa_profile);
        float onion = 1.0 + 0.045 * cos(r_norm * 22.0) * smoothstep(0.25, 0.92, r_norm);

        // Chromatic LoCA rim dispersion
        vec3 loca = dof_loca_tint(r_norm, s_coc, loca_str);

        // Exact flux-conserving area normalization (1 full-res pixel flux spread over disc)
        float area_px = max(pi * r_px * r_px / anamorphic, 1.0);
        vec3 contrib = s_rgb_meta[k].rgb * (mask * w_cat * w_sa * onion * occ / area_px) * loca;

        if (s_coc > 0.0) {
            splat_far += contrib;
        } else {
            splat_near += contrib;
        }
    }

    vec3 total_splat = min(max0(splat_far + splat_near), vec3(60000.0));
    if (any(isnan(total_splat)) || any(isinf(total_splat))) {
        total_splat = vec3(0.0);
    }
    imageStore(colorimg7, texel, vec4(total_splat, 0.0));
}
