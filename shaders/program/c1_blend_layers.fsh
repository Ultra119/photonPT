/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/c1_blend_layers
  Combine:
   - Solid layer
   - Translucent layer
   - Fog
   - Clouds in front of translucents
   - LoD water
   - Rainbow

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec3 fragment_color;

/* RENDERTARGETS: 0 */

#ifdef BLOOMY_FOG
layout(location = 1) out float bloomy_fog;

/* RENDERTARGETS: 0,3 */
#endif

in vec2 uv;

flat in vec3 ambient_color;
flat in vec3 water_ambient_color;
flat in vec3 light_color;

#ifdef WORLD_OVERWORLD
#include "/include/fog/overworld/parameters.glsl"
flat in OverworldFogParameters fog_params;
#endif

// ------------
//   Uniforms
// ------------

uniform sampler2D noisetex;
uniform sampler3D stbn_tex;

uniform sampler2D colortex0; // scene color
uniform sampler2D colortex3; // refraction data
uniform sampler2D colortex4; // sky map
uniform sampler2D colortex5; // scene history
uniform sampler2D colortex11; // clouds history
uniform sampler2D colortex12; // clouds data
uniform sampler2D colortex13; // rendered translucent layer
uniform sampler2D colortex2; // stained glass optical filter data

#ifdef LOD_MOD_ACTIVE
uniform sampler2D colortex1; // distant water gbuffer
#endif

uniform sampler2D depthtex0;
uniform sampler2D depthtex1;

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;

uniform mat4 shadowModelView;
uniform mat4 shadowProjection;

uniform vec3 cameraPosition;
uniform vec3 previousCameraPosition;

uniform float near;
uniform float far;

uniform float frameTimeCounter;
uniform float sunAngle;
uniform float rainStrength;
uniform float wetness;

uniform int worldTime;
uniform int moonPhase;
uniform int frameCounter;

uniform int isEyeInWater;
uniform float eyeAltitude;
uniform float blindness;
uniform float nightVision;
uniform float darknessFactor;

uniform vec3 light_dir;
uniform vec3 sun_dir;
uniform vec3 moon_dir;

uniform vec2 view_res;
uniform vec2 view_pixel_size;
uniform vec2 taa_offset;

uniform float eye_skylight;

uniform float biome_cave;
uniform float biome_may_rain;
uniform float biome_may_snow;

uniform float time_sunrise;
uniform float time_noon;
uniform float time_sunset;
uniform float time_midnight;

// ------------
//   Includes
// ------------

#define SSRT_LOD
#define TEMPORAL_REPROJECTION

#include "/include/fog/simple_fog.glsl"
#ifdef VL
#include "/include/fog/froxel_fog.glsl"
#endif
#include "/include/misc/lightning_flash.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/misc/material_masks.glsl"
#include "/include/sky/projection.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/encoding.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/space_conversion.glsl"

#ifdef WORLD_OVERWORLD
#include "/include/fog/overworld/analytic.glsl"
#include "/include/sky/clouds/sampling.glsl"

#if defined CLOUD_SHADOWS || defined LOD_MOD_ACTIVE
uniform sampler2D colortex8;
uniform mat4 shadowModelViewInverse;

#include "/include/lighting/cloud_shadows.glsl"
#endif
#endif

#ifdef LOD_MOD_ACTIVE
#include "/include/misc/distant_water.glsl"
#endif

#if defined VL
// Sample 3D froxel fog up to min(linear_z, z_far) and seamlessly stitch
// analytic far-field fog beyond z_far out to far / lod_render_distance / sky.
void sample_froxel_fog_with_far(
    vec2 coord,
    float linear_z,
    float ray_dist,
    float neg_view_dir_z,
    vec3 direction_world,
    bool is_sky,
    float z_far,
    float z_dither,
    bool use_trilinear,
    out vec3 out_transmittance,
    out vec3 out_scattering
) {
    float froxel_z = is_sky ? z_far : min(linear_z, z_far);
    froxel_sample_integrated(
        coord,
        froxel_z,
        z_far,
        z_dither,
        use_trilinear,
        out_scattering,
        out_transmittance
    );

    if (isEyeInWater != 0 || (!is_sky && linear_z <= z_far)) {
        return;
    }

    float inv_neg_vz = rcp(max(neg_view_dir_z, 1e-4));
    float d_frox_far = z_far * inv_neg_vz;

#if defined WORLD_OVERWORLD
#ifdef LOD_MOD_ACTIVE
    float fog_end = float(lod_render_distance);
#else
    float fog_end = far;
#endif
    float d_end = is_sky ? fog_end : min(ray_dist, fog_end);
    if (d_end > d_frox_far + 0.01) {
        vec3 eye_world = gbufferModelViewInverse[3].xyz + cameraPosition;
        vec3 p_start = eye_world + direction_world * d_frox_far;
        vec3 p_end = eye_world + direction_world * d_end;
#ifdef CLOUD_SHADOWS
        vec3 mid_scene = gbufferModelViewInverse[3].xyz
            + direction_world * (0.5 * (d_frox_far + d_end));
        float far_cloud_shadow = get_cloud_shadows_fast(colortex8, mid_scene);
#else
        const float far_cloud_shadow = 1.0;
#endif
        mat2x3 far_fog = air_fog_analytic(
            p_start,
            p_end,
            false,
            eye_skylight,
            far_cloud_shadow
        );
        out_scattering += out_transmittance * far_fog[0];
        out_transmittance *= far_fog[1];
    }
#elif defined WORLD_NETHER
    float d_end = is_sky ? far : min(ray_dist, far);
    if (d_end > d_frox_far + 0.01) {
        float far_len = d_end - d_frox_far;
        float nether_ext = 0.0055 * NETHER_FOG_INTENSITY;
        vec3 far_trans = vec3(exp(-nether_ext * far_len));
        vec3 far_scat = ambient_color * (0.82 * (vec3(1.0) - far_trans))
            * clamp01(1.0 - blindness - darknessFactor);
        out_scattering += out_transmittance * far_scat;
        out_transmittance *= far_trans;
    }
#elif defined WORLD_END
    float d_end = is_sky ? far : min(ray_dist, far);
    if (d_end > d_frox_far + 0.01) {
        float far_len = d_end - d_frox_far;
        float y_mid = cameraPosition.y + direction_world.y * (0.5 * (d_frox_far + d_end));
        float dens = exp2(min((y_mid - 64.0) * (-1.0 / 7.0), 0.0))
            * linear_step(0.0, 64.0, y_mid);
        const vec3 end_color = from_srgb(vec3(0.75, 0.33, 1.00));
        const vec3 ext_coeff = (exp2(-end_color) + vec3(1.0)) * (0.01 * 0.75);
        vec3 far_trans = exp(-ext_coeff * (dens * far_len));
        vec3 far_scat = ambient_color * (0.65 * (vec3(1.0) - far_trans));
        out_scattering += out_transmittance * far_scat;
        out_transmittance *= far_trans;
    }
#endif
}
#endif

#if defined WORLD_OVERWORLD
// Split the air integral at the effective cloud depth. With froxels (VL),
// read the exact volume integral at cloud_distance; otherwise use analytic
// airmass estimation.
vec3 blend_air_and_cloud(
    vec3 scene,
    vec3 fog_light,
    vec3 fog_transmission,
    vec4 cloud,
    float cloud_distance,
    vec3 direction
#ifdef VL
    ,
    vec2 coord,
    float neg_view_dir_z,
    float z_far,
    float z_dither,
    bool use_trilinear
#endif
) {
    vec3 result = scene * fog_transmission + fog_light;
#ifdef LOD_MOD_ACTIVE
    float fog_range = float(lod_render_distance);
#else
    float fog_range = far;
#endif
    if (cloud.a < 1.0 && cloud_distance < fog_range && isEyeInWater == 0) {
#ifdef VL
        vec3 cloud_trans, cloud_scat;
        sample_froxel_fog_with_far(
            coord,
            cloud_distance * neg_view_dir_z,
            cloud_distance,
            neg_view_dir_z,
            direction,
            false,
            z_far,
            z_dither,
            use_trilinear,
            cloud_trans,
            cloud_scat
        );
        result += cloud.rgb * max0(cloud_trans - fog_transmission)
            - (1.0 - cloud.a) * max0(fog_light - cloud_scat);
#else
        vec2 mass = air_fog_analytic_airmass(cameraPosition, direction, cloud_distance);
        vec3 front = exp(-fog_params.rayleigh_scattering_coeff * mass.x
                         -fog_params.mie_extinction_coeff * mass.y);
        vec3 difference = max0(front - fog_transmission);
        vec3 behind = difference / max(1.0 - fog_transmission, eps);
        result += cloud.rgb * difference - (1.0 - cloud.a) * behind * fog_light;
#endif
    }
    return result;
}
#endif

vec3 apply_optical_filter_709(vec3 background_color, vec3 filter_709) {
    if (min_of(filter_709) >= 0.999) {
        return background_color;
    }
    vec3 bg709 = max0(background_color * rec2020_to_rec709);
    return max0((bg709 * filter_709) * rec709_to_rec2020);
}

vec3 apply_glass_filter(vec3 background_color, vec4 glass_filter_data) {
    if (glass_filter_data.a <= 0.5) {
        return background_color;
    }

    return apply_optical_filter_709(background_color, glass_filter_data.rgb);
}

vec3 blend_layers_with_fog(
    vec3 background_color,
    vec4 translucent_color,
    vec4 glass_filter_data,
    vec3 front_position_world,
    vec3 back_position_world,
    float foreground_transmittance,
    bool is_translucent,
    bool is_water_surface,
    bool is_sky,
    bool front_is_hand,
    bool back_is_hand
#ifdef VL
    ,
    vec3 front_fog_trans,
    vec3 front_fog_scat,
    vec3 back_fog_trans,
    vec3 back_fog_scat
#endif
) {
    if (back_is_hand) {
        if (is_translucent) {
            background_color
                = apply_glass_filter(background_color, glass_filter_data);
        }

        return background_color * (1.0 - translucent_color.a)
            + translucent_color.rgb;
    }

    // Apply air/volumetric fog behind translucents (skip when looking into a
    // water volume, but keep behind-air fog on thin vertical waterfall curtains
    // flagged with glass_filter_data.a ~ 0.25).

    if (is_translucent && !(is_water_surface && isEyeInWater != 1 && glass_filter_data.a < 0.1)) {
#ifdef VL
        // Exact optical segment (front -> back) from the 3D froxel volume
        vec3 inv_front_t = rcp(max(front_fog_trans, vec3(1e-4)));
        vec3 seg_trans = clamp01(back_fog_trans * inv_front_t);
        vec3 seg_scat = max0(back_fog_scat - front_fog_scat) * inv_front_t;

        background_color = background_color * seg_trans
            + foreground_transmittance * seg_scat;
#elif defined WORLD_OVERWORLD
#ifdef CLOUD_SHADOWS
        vec3 fog_mid_scene = is_sky
            ? (front_position_world - cameraPosition)
            : (0.5 * (front_position_world + back_position_world)
               - cameraPosition);
        float behind_fog_shadow = get_cloud_shadows_fast(colortex8, fog_mid_scene);
#else
        const float behind_fog_shadow = 1.0;
#endif
        mat2x3 analytic_fog = air_fog_analytic(
            front_position_world,
            back_position_world,
            is_sky,
            eye_skylight,
            behind_fog_shadow
        );

        background_color = background_color * analytic_fog[1]
            + foreground_transmittance * analytic_fog[0];
#endif
    }

    if (is_translucent && glass_filter_data.a > 0.5) {
        // Physical optical filter for stained glass. The marker now lives in
        // colortex2, so water refraction data in colortex3 cannot trigger it.
        background_color
            = apply_glass_filter(background_color, glass_filter_data);
        return background_color * (1.0 - translucent_color.a)
            + translucent_color.rgb;
    }

    // Apply RGB Beer-Lambert water transmittance from colortex2 (linear Rec.709).
    if (is_translucent) {
        background_color
            = apply_optical_filter_709(background_color, glass_filter_data.rgb);
    }

    return background_color * (1.0 - translucent_color.a)
        + translucent_color.rgb;
}

void main() {
    ivec2 texel = ivec2(gl_FragCoord.xy);

    // Sample textures (defer colortex2/3/13 until needed to keep Wave64 VGPRs <= 64)

    float front_depth = texelFetch(depthtex0, texel, 0).x;
    float back_depth = texelFetch(depthtex1, texel, 0).x;

    // LoD mod support

#ifdef LOD_MOD_ACTIVE
    float front_depth_lod = texelFetch(lod_depth_tex, texel, 0).x;
    float back_depth_lod = texelFetch(lod_depth_tex_solid, texel, 0).x;

    bool front_is_lod_terrain = is_lod_terrain(front_depth, front_depth_lod);
    bool back_is_lod_terrain = is_lod_terrain(back_depth, back_depth_lod);

    bool is_translucent_lod = front_depth_lod != back_depth_lod;
#else
#define front_depth_lod front_depth
#define back_depth_lod back_depth
#define front_is_lod_terrain false
#define back_is_lod_terrain false
#define is_translucent_lod false
#endif

    bool is_translucent = front_depth != back_depth;
    bool is_sky = back_depth == 1.0 && back_depth_lod == 1.0;

    // Space conversions

    bool front_is_hand;
    bool back_is_hand;
    fix_hand_depth(front_depth, front_is_hand);
    fix_hand_depth(back_depth, back_is_hand);

    vec3 front_position_screen
        = vec3(uv, front_is_lod_terrain ? front_depth_lod : front_depth);
    bool still_sky = is_sky && !is_translucent && !is_translucent_lod
        && isEyeInWater == 0 && sky_is_stationary(colortex4);
    vec3 front_position_view = screen_to_view_space(
        front_position_screen,
        !still_sky,
        front_is_lod_terrain
    );
    vec3 front_position_scene = view_to_scene_space(front_position_view);
#if !defined VL || defined LOD_MOD_ACTIVE
    vec3 front_position_world = front_position_scene + cameraPosition;
#else
    vec3 front_position_world = vec3(0.0);
#endif

    vec3 back_position_screen
        = vec3(uv, back_is_lod_terrain ? back_depth_lod : back_depth);
    vec3 back_position_view
        = screen_to_view_space(back_position_screen, !still_sky, back_is_lod_terrain);
    float back_view_dist = length(back_position_view);
    float back_linear_z = max0(-back_position_view.z);
#if !defined VL || defined LOD_MOD_ACTIVE
    vec3 back_position_world
        = view_to_scene_space(back_position_view) + cameraPosition;
#else
    vec3 back_position_world = vec3(0.0);
#endif

    vec3 direction_world;
    float view_distance;
    length_normalize(
        front_position_scene - gbufferModelViewInverse[3].xyz,
        direction_world,
        view_distance
    );

#if defined VL
    bool front_is_sky = front_depth == 1.0 && !front_is_lod_terrain;
    float froxel_z_far = froxel_current_max_dist(far, isEyeInWater);
    float front_linear_z = max0(-front_position_view.z);
    float neg_view_dir_z = max(front_linear_z * rcp(max(length(front_position_view), 1e-4)), 1e-4);
    float z_dither = 0.0;
    // Always use exact 8-tap trilinear Z-interpolation in the integrated froxel
    // volume: Z-slice blue-noise dithering causes harsh grain on thick (>50 m)
    // slices in motion and dotty patterns up close.
    const bool froxel_use_trilinear = true;

    vec3 fog_transmittance, fog_scattering;
    sample_froxel_fog_with_far(
        uv,
        front_linear_z,
        view_distance,
        neg_view_dir_z,
        direction_world,
        front_is_sky,
        froxel_z_far,
        z_dither,
        froxel_use_trilinear,
        fog_transmittance,
        fog_scattering
    );
#endif

    vec4 refraction_data = is_translucent ? texelFetch(colortex3, texel, 0) : vec4(0.0);
    vec4 glass_filter_data = is_translucent ? texelFetch(colortex2, texel, 0) : vec4(1.0, 1.0, 1.0, 0.0);
    bool is_water_surface
        = is_translucent && glass_filter_data.a < 0.1 && refraction_data != vec4(0.0);

#if defined VL
    f16vec3 back_fog_trans_h = f16vec3(min(fog_transmittance, vec3(65504.0)));
    f16vec3 back_fog_scat_h = f16vec3(min(fog_scattering, vec3(65504.0)));
    if (is_translucent && !(is_water_surface && isEyeInWater != 1 && glass_filter_data.a < 0.1) && !back_is_hand) {
        vec3 bft, bfs;
        sample_froxel_fog_with_far(
            uv,
            back_linear_z,
            back_view_dist,
            neg_view_dir_z,
            direction_world,
            is_sky,
            froxel_z_far,
            z_dither,
            froxel_use_trilinear,
            bft,
            bfs
        );
        back_fog_trans_h = f16vec3(min(bft, vec3(65504.0)));
        back_fog_scat_h = f16vec3(min(bfs, vec3(65504.0)));
    }
#endif

    // Refraction

    ivec2 full_size = textureSize(depthtex1, 0);
    ivec2 full_active = clamp(
        ivec2(ceil(vec2(full_size) * taau_render_scale - 0.5)),
        ivec2(1),
        full_size
    );
    vec2 fb_min = vec2(0.5) / vec2(full_size);
    vec2 fb_max = (vec2(full_active) - 0.5) / vec2(full_size);

    vec2 refracted_uv = uv;
    ivec2 transl_texel = texel;
    float layer_dist = abs(view_distance - back_view_dist);

#if REFRACTION != REFRACTION_OFF
    if (is_translucent && refraction_data != vec4(0.0)) {
        vec2 normal_tangent = vec2(
            unsplit_2x8(refraction_data.xy) * 2.0 - 1.0,
            unsplit_2x8(refraction_data.zw) * 2.0 - 1.0
        );

        vec2 candidate_uv = uv
            + normal_tangent.xy * rcp(max(view_distance, 1.0))
                * min(layer_dist, 8.0) * (0.1 * REFRACTION_INTENSITY);

        // Validate the refracted sample in the scaled framebuffer domain and
        // compare positive linear view depth across vanilla and LoD providers.
        if (clamp01(candidate_uv) == candidate_uv) {
            vec2 candidate_fb
                = clamp(candidate_uv * taau_render_scale, fb_min, fb_max);
            ivec2 refracted_texel = clamp(
                ivec2(candidate_fb * vec2(full_size)),
                ivec2(0),
                full_active - 1
            );
            float depth_refracted = texelFetch(depthtex1, refracted_texel, 0).x;
            float z_refracted;
#ifdef LOD_MOD_ACTIVE
            if (depth_refracted >= 1.0) {
                float depth_lod_ref
                    = texelFetch(lod_depth_tex_solid, refracted_texel, 0).x;
                z_refracted = depth_lod_ref < 1.0
                    ? screen_to_view_space_depth(
                          lod_projection_matrix_inverse,
                          depth_lod_ref
                      )
                    : 1e6;
            } else
#endif
            {
                fix_hand_depth(depth_refracted);
                z_refracted = depth_refracted < 1.0
                    ? screen_to_view_space_depth(
                          gbufferProjectionInverse,
                          depth_refracted
                      )
                    : 1e6;
            }

            float front_z = -front_position_view.z;
            bool valid_refract = z_refracted >= front_z;
            if (valid_refract && !is_water_surface) {
                // Prevent distant sky/ocean pixels behind glass from pulling
                // adjacent near window frames/walls across the silhouette edge.
                float back_z = is_sky ? 1e6 : back_linear_z;
                if (z_refracted < back_z * 0.5 && z_refracted < front_z + 2.5) {
                    valid_refract = false;
                }
            }
            if (valid_refract) {
                refracted_uv = candidate_uv;
                if (!is_water_surface) {
                    // Keep behind-glass translucent layers (water reflections &
                    // Beer-Lambert absorption in colortex13/colortex2) locked to
                    // the refracted background when staying on the same glass pane.
                    float depth_front_ref = texelFetch(depthtex0, refracted_texel, 0).x;
                    bool ref_front_hand;
                    fix_hand_depth(depth_front_ref, ref_front_hand);
                    if (!ref_front_hand && depth_front_ref < depth_refracted) {
                        float z_front_ref = screen_to_view_space_depth(
                            gbufferProjectionInverse,
                            depth_front_ref
                        );
                        if (abs(z_front_ref - front_z) < 0.35 + 0.08 * front_z) {
                            transl_texel = refracted_texel;
                        }
                    }
                }
            }
        }
    }
#endif

    vec2 refracted_fb_uv
        = clamp(refracted_uv * taau_render_scale, fb_min, fb_max);
    fragment_color = texture(colortex0, refracted_fb_uv).rgb;
    vec4 translucent_color = texelFetch(colortex13, transl_texel, 0);
    if (transl_texel != texel) {
        glass_filter_data = texelFetch(colortex2, transl_texel, 0);
    }
    // Deferred shading already integrated clouds over the opaque surface.
    // Keep its background premultiplied by cloud transmission, separating
    // only the foreground source while blending water, glass and fog.
    vec4 foreground = vec4(0.0, 0.0, 0.0, 1.0);
#if defined WORLD_OVERWORLD
    float cloud_distance;
    vec4 cloud = read_clouds_and_aurora(refracted_uv, cloud_distance);
    if (cloud_distance < view_distance && !front_is_hand && !back_is_hand) {
        foreground = cloud;
        fragment_color -= foreground.rgb;
        translucent_color.rgb *= foreground.a;
    }
#endif

    // Draw LoD water

#if defined LOD_MOD_ACTIVE
    if (front_depth_lod != back_depth_lod) {
        // if there is a layer of LoD water behind the translucent layer, these
        // will store the position of that layer
        vec3 lod_position_screen = front_position_screen;
        vec3 lod_position_view = front_position_view;
        vec3 lod_position_world = front_position_world;

        // detect whether translucent LoD terrain may be behind the translucent
        // layer
        float z_mc
            = screen_to_view_space_depth(gbufferProjectionInverse, front_depth);
        float z_lod = screen_to_view_space_depth(
            lod_projection_matrix_inverse,
            front_depth_lod
        );

        const float error_margin = 1.0;
        bool lod_behind_translucent
            = z_lod > z_mc + error_margin && back_depth == 1.0;

        if (front_is_lod_terrain || lod_behind_translucent) {
            if (lod_behind_translucent) {
                lod_position_screen = vec3(uv, front_depth_lod);
                lod_position_view = screen_to_view_space(
                    lod_projection_matrix_inverse,
                    lod_position_screen,
                    true
                );
                lod_position_world
                    = view_to_scene_space(lod_position_view) + cameraPosition;
            }

            // Unpack gbuffer data

            vec4 gbuffer_data = texelFetch(colortex1, texel, 0);
#ifdef VOXY
            // Opaque LoD pixels still hold their original G-buffer here.
            bool is_water = is_translucent_lod
                && unpack_unorm_2x8(gbuffer_data.y).y > 0.0;
#endif

            mat4x2 data = mat4x2(
                unpack_unorm_2x8(gbuffer_data.x),
                unpack_unorm_2x8(gbuffer_data.y),
                unpack_unorm_2x8(gbuffer_data.z),
                unpack_unorm_2x8(gbuffer_data.w)
            );

            vec3 tint = vec3(data[0], data[1].x);
            vec3 flat_normal = decode_unit_vector(data[2]);
            vec2 light_levels = data[3];

#ifdef DISTANT_HORIZONS
            uint material_mask = uint(255.0 * data[1].y);
            bool is_water = material_mask == MATERIAL_WATER;
#else
            float water_alpha = data[1].y;
#endif

            if (is_water) { // Water
                vec3 water_transmittance;
                vec3 water_color = draw_distant_water(
                    lod_position_screen,
                    lod_position_view,
                    lod_position_world,
                    direction_world,
                    flat_normal,
                    tint,
                    light_levels,
                    length_knowing_direction(
                        cameraPosition - lod_position_world,
                        direction_world
                    ),
                    length_knowing_direction(
                        lod_position_world - back_position_world,
                        direction_world
                    ),
                    water_transmittance
                );

                fragment_color = fragment_color * water_transmittance
                    + foreground.a * water_color;
            }

            back_position_world = lod_behind_translucent
                ? lod_position_world
                : back_position_world;
        }
    }
#endif

    // Blend layers

    fragment_color = blend_layers_with_fog(
        fragment_color,
        translucent_color,
        glass_filter_data,
        front_position_world,
        back_position_world,
        foreground.a,
        is_translucent,
        is_water_surface,
        is_sky,
        front_is_hand,
        back_is_hand
#ifdef VL
        ,
        fog_transmittance,
        fog_scattering,
        vec3(back_fog_trans_h),
        vec3(back_fog_scat_h)
#endif
    );

    fragment_color += foreground.rgb;

    // Blend fog

#if defined VL
    // Volumetric fog

#if defined WORLD_OVERWORLD
    fragment_color = blend_air_and_cloud(
        fragment_color,
        fog_scattering,
        fog_transmittance,
        foreground,
        cloud_distance,
        direction_world,
        uv,
        neg_view_dir_z,
        froxel_z_far,
        z_dither,
        froxel_use_trilinear
    );
#else
    fragment_color = fragment_color * fog_transmittance + fog_scattering;
#endif

#ifdef BLOOMY_FOG
    bloomy_fog
        = clamp01(dot(fog_transmittance, vec3(luminance_weights_rec2020)));
    bloomy_fog = isEyeInWater == 1.0 ? sqrt(bloomy_fog) : bloomy_fog;
#endif
#endif

#if !defined VL
    // Analytic fog

    if (isEyeInWater == 1) {
        // Underwater fog
        vec3 uw_light_dir = light_dir;
#ifdef SNELLS_WINDOW
        if (light_dir.y > 0.0) {
            const float air_over_water = 1.000293 / 1.333;
            uw_light_dir
                = -refract(-light_dir, vec3(0.0, 1.0, 0.0), air_over_water);
        }
#endif
        float LoV = dot(direction_world, uw_light_dir);
        const vec3 underwater_abs
            = vec3(
                  WATER_ABSORPTION_R_UNDERWATER,
                  WATER_ABSORPTION_G_UNDERWATER,
                  WATER_ABSORPTION_B_UNDERWATER
              )
            * rec709_to_working_color * 0.85;

        mat2x3 analytic_fog = water_fog_simple(
            light_color,
            water_ambient_color,
            underwater_abs,
            vec2(0.0, eye_skylight),
            view_distance,
            LoV,
            15.0 * (1.0 - eye_skylight)
        );

        fragment_color *= analytic_fog[1];
        fragment_color += analytic_fog[0];

#ifdef BLOOMY_FOG
        bloomy_fog = sqrt(clamp01(dot(analytic_fog[1], vec3(0.33))));
#endif
    } else {
#if defined WORLD_OVERWORLD
        // Overworld fog
#ifdef CLOUD_SHADOWS
#ifdef LOD_MOD_ACTIVE
        float fog_end = float(lod_render_distance);
#else
        float fog_end = far;
#endif
        vec3 fog_sample_scene = is_sky
            ? direction_world * (0.5 * fog_end)
            : 0.5 * front_position_scene;
        float analytic_fog_shadow
            = get_cloud_shadows_fast(colortex8, fog_sample_scene);
#else
        const float analytic_fog_shadow = 1.0;
#endif

        mat2x3 analytic_fog = air_fog_analytic(
            cameraPosition,
            front_position_world,
            is_sky,
            eye_skylight,
            analytic_fog_shadow
        );

        fragment_color = blend_air_and_cloud(
            fragment_color, analytic_fog[0], analytic_fog[1],
            foreground, cloud_distance, direction_world
        );

#ifdef BLOOMY_FOG
        bloomy_fog
            = clamp01(dot(analytic_fog[1], vec3(luminance_weights_rec2020)));
        bloomy_fog = isEyeInWater == 1 ? sqrt(bloomy_fog) : bloomy_fog;
#endif
#else
#ifdef BLOOMY_FOG
        bloomy_fog = 1.0;
#endif
#endif
    }
#endif

#ifdef BLOOMY_FOG
#if defined WORLD_NETHER
#ifdef VL
    bloomy_fog = bloomy_fog * 0.33 + 0.67;
#else
    bloomy_fog
        = spherical_fog(
              view_distance,
              nether_fog_start,
              nether_bloomy_fog_density
          ) * 0.33
        + 0.67;
#endif
#elif defined WORLD_END
    bloomy_fog = bloomy_fog * 0.5 + 0.5;
#endif
#endif
}
