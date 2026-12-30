#ifndef INCLUDE_LIGHTING_SHADOWS_SIGMA_DENOISE
#define INCLUDE_LIGHTING_SHADOWS_SIGMA_DENOISE

// Shared Wave32 SIGMA spatiotemporal denoiser primitives used by BOTH
// PT Sun Shadows (deferred3_e/f/g) and Full-Res PT Direct Blocklight
// (deferred3_h/i/j in Overworld/End, deferred3_e/f/g in Nether).
// Zero dynamically indexed const arrays (FArr = 0) and value-returning helpers
// (UPhi = 0) for spill-free RDNA2 Wave32 execution on OpenGL and Vulkan.

float sigma_luma(vec3 c) {
    return dot(c, vec3(0.2627, 0.6780, 0.0593));
}

uint sigma_pack_guide(float linear_z, float normal_code) {
    uint z_half = packHalf2x16(vec2(clamp(linear_z, 0.0, 65000.0), 0.0)) & 0xFFFFu;
    uint n_u16 = uint(clamp(round(normal_code * 65535.0), 0.0, 65535.0));
    return z_half | (n_u16 << 16u);
}

void sigma_unpack_guide(uint packed_guide, out float linear_z, out float normal_code) {
    linear_z = unpackHalf2x16(packed_guide & 0xFFFFu).x;
    normal_code = float(packed_guide >> 16u) * (1.0 / 65535.0);
}

// Branchless 3x3 Gaussian tap weight (dx, dy in {-1, 0, 1}), FArr = 0.
float sigma_gauss3_weight(int dx, int dy) {
    return ((dx == 0) ? 0.5 : 0.25) * ((dy == 0) ? 0.5 : 0.25);
}

// Reconstruct previous view-space position directly from gbufferPreviousProjection
// (Iris does not expose gbufferPreviousProjectionInverse). Exact across FOV changes.
vec3 sigma_reconstruct_prev_view(
    ivec2 tap, ivec2 full_size, vec2 jitter, vec2 inv_proj_xy, vec2 proj_off_xy, float linear_z
) {
    vec2 ndc_xy = rtgi_raster_ndc(vec2(tap) + 0.5, full_size, jitter);
    vec3 ray = vec3(
        ndc_xy.x * inv_proj_xy.x + proj_off_xy.x,
        ndc_xy.y * inv_proj_xy.y + proj_off_xy.y,
        -1.0
    );
    return ray * linear_z;
}

vec3 sigma_filter_view_pos(
    ivec2 tap, ivec2 full_size, vec2 jitter, float linear_z, mat4 proj_inv
) {
    vec2 ndc_xy = rtgi_raster_ndc(vec2(tap) + 0.5, full_size, jitter);
    return vec3(
        ndc_xy.x * proj_inv[0].x + proj_inv[3].x,
        ndc_xy.y * proj_inv[1].y + proj_inv[3].y,
        -1.0
    ) * linear_z;
}

vec2 sigma_clamp_axis(vec2 axis, float min_len, float max_len, vec2 fallback_dir) {
    float len = length(axis);
    if (len < 1e-4) {
        return fallback_dir * min_len;
    }
    return axis * (clamp(len, min_len, max_len) * rcp(len));
}

// Project a circular light penumbra cone onto the receiver's 3D tangent plane
// into screen-space elliptical axes (major along light_dir, minor perpendicular).
// Returns vec4(axis_major.xy, axis_minor.xy) by value.
vec4 sigma_project_tangent_ellipse(
    vec3 center_view,
    vec3 center_normal_view,
    vec3 view_light_vec,
    float penumbra_world,
    float pixel_footprint,
    ivec2 full_active,
    mat4 proj,
    float pass_scale,
    float min_axis_px,
    float max_axis_px
) {
    float NoL = clamp01(dot(center_normal_view, view_light_vec));
    vec3 light_tang = view_light_vec - center_normal_view * dot(view_light_vec, center_normal_view);
    float lt_len_sq = dot(light_tang, light_tang);
    vec3 major_3d;
    if (lt_len_sq > 1e-5) {
        major_3d = light_tang * inversesqrt(lt_len_sq);
    } else {
        vec3 ref_v = abs(center_normal_view.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        major_3d = normalize(cross(ref_v, center_normal_view));
    }
    vec3 minor_3d = cross(center_normal_view, major_3d);

    float r_minor = max(penumbra_world, pixel_footprint);
    float aniso = min(rcp(max(NoL, 0.22)), 3.2);
    float r_major = r_minor * aniso;

    float inv_neg_z = rcp(max(-center_view.z, 0.05));
    vec2 proj_px_scale = vec2(proj[0].x, proj[1].y)
        * (0.5 * vec2(full_active) * inv_neg_z);
    vec2 p_xy_over_z = center_view.xy * (-inv_neg_z);

    vec2 raw_major_px = (major_3d.xy - p_xy_over_z * major_3d.z) * proj_px_scale * r_major;
    vec2 raw_minor_px = (minor_3d.xy - p_xy_over_z * minor_3d.z) * proj_px_scale * r_minor;

    vec2 axis_major = sigma_clamp_axis(
        raw_major_px * pass_scale, min_axis_px, max_axis_px, vec2(1.0, 0.0)
    );
    vec2 axis_minor = sigma_clamp_axis(
        raw_minor_px * pass_scale, min_axis_px, max_axis_px, vec2(0.0, 1.0)
    );
    return vec4(axis_major, axis_minor);
}

#endif // INCLUDE_LIGHTING_SHADOWS_SIGMA_DENOISE
