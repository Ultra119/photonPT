#if !defined INCLUDE_POST_PROCESSING_LENS_FLARE_COMMON
#define INCLUDE_POST_PROCESSING_LENS_FLARE_COMMON

// Physical Non-Paraxial 3D Snell Multi-Element Ray-Traced Lens Flare (Vulkan Movie)
// (Hullin et al. SIGGRAPH 2011 / Lee & Eisemann real glass prescription tracing)
//
// bufferObject.12 = 558,336 bytes (fits in L2 cache):
//   - 8 light sources: 0 = Sun (on & off-screen), 1 = Moon (on & off-screen),
//     2..7 = Top-6 brightest isolated on-screen light clusters
//   - 16 high-energy 2-bounce ghost pairs per source -> 128 ghosts max
//   - 13x13 non-paraxial 3D Snell ray grid -> 12x12 = 144 caustic quads grouped into
//     4x4 = 16 macro-AABBs (3x3 quads each) with smooth per-vertex Jacobian caustics
//     (zero flat-shaded triangle seams!), crisp analytic N-blade iris clipping,
//     smooth circular barrel cat's-eye, Abbe dispersion, and MgF2 Airy interference.
//
// RADV/SPIR-V hygiene: ZERO file-scope const arrays (pure switch helpers -> 0 scratch!).

const int FLARE_MAX_SOURCES    = 8;
const int FLARE_GHOSTS_PER_SRC = 16;
const int FLARE_MAX_GHOSTS     = 128; // 8 * 16
const int FLARE_GRID           = 13;
const int FLARE_GRID_VERTS     = 169; // 13 * 13
const int FLARE_MACRO_DIM      = 4;
const int FLARE_MACRO_BLOCKS   = 16;  // 4 * 4 (each covers 3x3 quads)

#ifdef LENS_FLARE_RW
layout(std430, binding = 12) buffer LensFlareBuffer {
#else
layout(std430, binding = 12) readonly buffer LensFlareBuffer {
#endif
    // Source descriptors (8 x 32 B = 256 B)
    // src_dir_vis[s] = (screen_uv.x, screen_uv.y, view_dir.z, visibility_weight)
    vec4 src_dir_vis[FLARE_MAX_SOURCES];
    // src_rgb_ang[s] = (radiance.r, radiance.g, radiance.b, off_axis_rad)
    vec4 src_rgb_ang[FLARE_MAX_SOURCES];

    // Ghost descriptors (128 x 48 B = 6,144 B)
    // ghost_aabb[g]  = (min_u, min_v, max_u, max_v); max_u < min_u -> inactive
    vec4 ghost_aabb[FLARE_MAX_GHOSTS];
    // ghost_meta[g]  = (disp_uv.x, disp_uv.y, pupil_cell_area, src_index_f)
    vec4 ghost_meta[FLARE_MAX_GHOSTS];
    // ghost_tint[g]  = (airy_r, airy_g, airy_b, energy_scale)
    vec4 ghost_tint[FLARE_MAX_GHOSTS];

    // Macro-block AABBs: 128 * 16 = 2,048 vec4 (32,768 B)
    vec4 macro_aabb[FLARE_MAX_GHOSTS * FLARE_MACRO_BLOCKS];

    // Traced non-paraxial 13x13 ray grid: 128 * 169 = 21,632 vec4 (346,112 B)
    // (sensor_uv.x, sensor_uv.y, stop_uv.x, stop_uv.y); stop_uv.x > 10.0 -> invalid/TIR
    vec4 grid_uv_stop[FLARE_MAX_GHOSTS * FLARE_GRID_VERTS];
    // Per-vertex (max_barrel_r, smooth_vertex_caustic): 21,632 vec2 (173,056 B)
    // Gouraud-interpolated across every triangle -> ZERO flat triangle seams or faceted creases!
    vec2 grid_br_caustic[FLARE_MAX_GHOSTS * FLARE_GRID_VERTS];
} lens_flare;

struct LensSurface {
    float z;       // Axial vertex position (mm, front element at z = 0)
    float R;       // Radius of curvature (mm, 0 = flat/stop, >0 convex to -z, <0 concave)
    float h;       // Clear semi-aperture radius (mm)
    float n_d;     // Refractive index AFTER surface at 587.6nm (1.0 = air)
    float abbe;    // Abbe number V_d of medium AFTER surface (0 = air)
    float coat_mul;// Relative coating thickness multiplier per interface (natural element variety)
    bool  is_stop; // True for the mechanical polygonal iris diaphragm
    bool  cyl_x;   // True for horizontal-power cylindrical anamorphic element
};

// Surface count & sensor plane for the 3 physical optical prescriptions:
//   0 = Double-Gauss 50mm f/1.4 (Planar / Biotar / ARRI / Helios / Street / Tele)
//   1 = Cooke Triplet / Speed Panchro 50mm f/2 (Vintage 1970s)
//   2 = Anamorphic 2x Front-Cylinder + Double-Gauss (Panavision C-Series)
int lens_surface_count(uint design) {
    if (design == 1u) return 7;
    return 9;
}

float lens_sensor_z(uint design) {
    if (design == 1u) return 66.0;
    if (design == 2u) return 82.0;
    return 74.0;
}

float lens_entrance_radius(uint design, float f_stop) {
    float r_max = (design == 1u) ? 16.5 : 19.5;
    return clamp(26.0 / max(f_stop, 1.2), 3.0, r_max);
}

LensSurface lens_get_surface(uint design, int idx, float f_stop) {
    LensSurface s;
    s.z = 0.0; s.R = 0.0; s.h = 18.0; s.n_d = 1.0; s.abbe = 0.0;
    s.coat_mul = 1.0; s.is_stop = false; s.cyl_x = false;

    if (design == 1u) {
        // Cooke Triplet / Speed Panchro 50mm f/2 (7 interfaces, stop at 4)
        switch (idx) {
            case 0: s.z =  0.0; s.R =   22.0; s.h = 17.5; s.n_d = 1.620; s.abbe = 60.3; s.coat_mul = 1.00; break;
            case 1: s.z =  4.6; s.R = -160.0; s.h = 17.0; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.92; break;
            case 2: s.z = 11.2; s.R =  -21.5; s.h = 13.0; s.n_d = 1.620; s.abbe = 36.3; s.coat_mul = 1.08; break;
            case 3: s.z = 13.8; s.R =   20.2; s.h = 12.5; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.96; break;
            case 4: s.z = 16.5; s.R =    0.0; s.h = clamp(24.0 / max(f_stop, 1.4), 2.0, 12.5); s.is_stop = true; break;
            case 5: s.z = 21.8; s.R =   72.0; s.h = 15.5; s.n_d = 1.620; s.abbe = 60.3; s.coat_mul = 1.04; break;
            default: s.z = 26.2; s.R = -18.5; s.h = 16.0; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.90; break;
        }
        return s;
    }

    if (design == 2u) {
        // Anamorphic 2x: Front Afocal Cylindrical Pair + Double-Gauss Core (9 interfaces, stop at 4)
        // Interfaces 0-1: front afocal cylinder (cyl_x=true), 2-3: front positive meniscus,
        // 4: iris stop, 5-6: rear negative meniscus, 7-8: rear collector crown
        switch (idx) {
            case 0: s.z =  0.0; s.R =  -85.0; s.h = 24.0; s.n_d = 1.620; s.abbe = 45.0; s.coat_mul = 0.95; s.cyl_x = true; break;
            case 1: s.z =  4.0; s.R =  115.0; s.h = 23.0; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 1.08; s.cyl_x = true; break;
            case 2: s.z = 10.0; s.R =   24.5; s.h = 20.0; s.n_d = 1.720; s.abbe = 29.5; s.coat_mul = 1.00; break;
            case 3: s.z = 16.5; s.R =   15.5; s.h = 16.0; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.94; break;
            case 4: s.z = 22.5; s.R =    0.0; s.h = clamp(25.0 / max(f_stop, 1.4), 2.2, 14.0); s.is_stop = true; break;
            case 5: s.z = 28.5; s.R =  -16.8; s.h = 16.0; s.n_d = 1.650; s.abbe = 33.8; s.coat_mul = 1.05; break;
            case 6: s.z = 35.2; s.R =  -26.5; s.h = 19.0; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.92; break;
            case 7: s.z = 36.5; s.R =   78.0; s.h = 20.0; s.n_d = 1.690; s.abbe = 54.7; s.coat_mul = 1.12; break;
            default: s.z = 42.0; s.R = -44.0; s.h = 20.5; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.98; break;
        }
        return s;
    }

    // Design 0: Classic 6-Element Double-Gauss 50mm f/1.4 (Planar / Biotar / ARRI / Helios)
    // 9 interfaces (0..8), iris diaphragm stop at index 4
    switch (idx) {
        case 0: s.z =  0.0; s.R =   36.0; s.h = 20.5; s.n_d = 1.670; s.abbe = 47.0; s.coat_mul = 1.00; break;
        case 1: s.z =  5.2; s.R =  120.0; s.h = 19.5; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.92; break;
        case 2: s.z =  6.2; s.R =   23.5; s.h = 17.5; s.n_d = 1.720; s.abbe = 29.5; s.coat_mul = 1.07; break;
        case 3: s.z = 12.8; s.R =   15.2; s.h = 14.5; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.96; break;
        case 4: s.z = 19.0; s.R =    0.0; s.h = clamp(25.0 / max(f_stop, 1.2), 2.2, 13.5); s.is_stop = true; break;
        case 5: s.z = 25.0; s.R =  -16.5; s.h = 14.5; s.n_d = 1.650; s.abbe = 33.8; s.coat_mul = 1.05; break;
        case 6: s.z = 31.8; s.R =  -26.0; s.h = 17.5; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.90; break;
        case 7: s.z = 33.0; s.R =   78.0; s.h = 19.0; s.n_d = 1.690; s.abbe = 54.7; s.coat_mul = 1.11; break;
        default: s.z = 38.5; s.R = -44.0; s.h = 19.5; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.97; break;
    }
    return s;
}

// Top 16 prominent 2-bounce reflection pairs (b1 > b2, neither is the iris stop):
// Ray travels forward to b1, reflects backward to b2, reflects forward to sensor!
ivec2 lens_get_ghost_pair(uint design, int g) {
    if (design == 1u) {
        // Cooke Triplet (interfaces 0,1,2,3, [stop=4], 5,6 -> 15 unique pairs)
        switch (g) {
            case  0: return ivec2(5, 3);
            case  1: return ivec2(6, 3);
            case  2: return ivec2(5, 2);
            case  3: return ivec2(6, 2);
            case  4: return ivec2(5, 1);
            case  5: return ivec2(6, 1);
            case  6: return ivec2(5, 0);
            case  7: return ivec2(6, 0);
            case  8: return ivec2(3, 1);
            case  9: return ivec2(3, 0);
            case 10: return ivec2(2, 0);
            case 11: return ivec2(2, 1);
            case 12: return ivec2(6, 5);
            case 13: return ivec2(3, 2);
            case 14: return ivec2(1, 0);
            default: return ivec2(-1, -1);
        }
    }
    if (design == 2u) {
        // Anamorphic Front-Cylinder (0,1 = cylinder) + Double-Gauss (stop=4, glass=0,1,2,3,5,6,7,8)
        switch (g) {
            case  0: return ivec2(5, 0); // Cylinder bounces -> horizontal curved blue anamorphic ghosts!
            case  1: return ivec2(6, 0);
            case  2: return ivec2(7, 0);
            case  3: return ivec2(8, 0);
            case  4: return ivec2(5, 1);
            case  5: return ivec2(6, 1);
            case  6: return ivec2(7, 1);
            case  7: return ivec2(8, 1);
            case  8: return ivec2(5, 3);
            case  9: return ivec2(6, 3);
            case 10: return ivec2(7, 3);
            case 11: return ivec2(8, 3);
            case 12: return ivec2(5, 2);
            case 13: return ivec2(6, 2);
            case 14: return ivec2(8, 2);
            default: return ivec2(8, 5);
        }
    }
    // Design 0: Double-Gauss (interfaces 0,1,2,3, [stop=4], 5,6,7,8)
    switch (g) {
        case  0: return ivec2(5, 3);
        case  1: return ivec2(6, 3);
        case  2: return ivec2(7, 3);
        case  3: return ivec2(8, 3);
        case  4: return ivec2(5, 2);
        case  5: return ivec2(6, 2);
        case  6: return ivec2(7, 2);
        case  7: return ivec2(8, 2);
        case  8: return ivec2(5, 1);
        case  9: return ivec2(6, 1);
        case 10: return ivec2(7, 1);
        case 11: return ivec2(8, 1);
        case 12: return ivec2(5, 0);
        case 13: return ivec2(6, 0);
        case 14: return ivec2(8, 0);
        default: return ivec2(8, 5);
    }
}

// Cauchy chromatic glass refractive index n(lambda_nm) from (n_d, Abbe V_d)
float lens_glass_ior(float n_d, float abbe, float lambda_nm) {
    if (n_d <= 1.001 || abbe <= 1.0) {
        return 1.0;
    }
    // Exact d-line (587.6nm) dispersion slope scaled by Abbe V_d
    float ratio = (587.6 * 587.6) / (lambda_nm * lambda_nm);
    return n_d + ((n_d - 1.0) / abbe) * (ratio - 1.0) * 0.58;
}

// Exact Thin-Film MgF2 Quarter-Wave Airy Reflectance R(lambda_nm, cos_theta_i, d_nm).
// When d_nm < 10.0 (Uncoated glass), reduces to exact unpolarized Fresnel reflectance!
float lens_thin_film_reflectance(
    float n0,
    float n2,
    float cos_i,
    float lambda_nm,
    float d_nm
) {
    float ci = clamp(abs(cos_i), 0.05, 1.0);
    float sin2_i = max0(1.0 - ci * ci);

    if (d_nm < 10.0) {
        // Exact unpolarized Fresnel (s + p average) for uncoated glass (~4-6% per bounce!)
        float eta = n0 / max(n2, 1.0);
        float sin2_t = eta * eta * sin2_i;
        if (sin2_t >= 1.0) return 1.0;
        float ct = sqrt(max0(1.0 - sin2_t));
        float rs = (n0 * ci - n2 * ct) / max(n0 * ci + n2 * ct, 1e-5);
        float rp = (n2 * ci - n0 * ct) / max(n2 * ci + n0 * ct, 1e-5);
        return clamp01(0.5 * (rs * rs + rp * rp));
    }

    // Single-layer MgF2 anti-reflective coating (n_c = 1.38)
    const float n1 = 1.38;
    float sin2_1 = (n0 / n1) * (n0 / n1) * sin2_i;
    float sin2_2 = (n0 / max(n2, 1.0)) * (n0 / max(n2, 1.0)) * sin2_i;
    if (sin2_1 >= 0.999 || sin2_2 >= 0.999) {
        return 0.65;
    }
    float c1 = sqrt(1.0 - sin2_1);
    float c2 = sqrt(1.0 - sin2_2);

    // Effective angle-dependent Fresnel amplitudes at n0->n1 and n1->n2
    float r1s = (n0 * ci - n1 * c1) / max(n0 * ci + n1 * c1, 1e-5);
    float r1p = (n1 * ci - n0 * c1) / max(n1 * ci + n0 * c1, 1e-5);
    float r2s = (n1 * c1 - n2 * c2) / max(n1 * c1 + n2 * c2, 1e-5);
    float r2p = (n2 * c1 - n1 * c2) / max(n2 * c1 + n1 * c2, 1e-5);

    // Optical path phase shift delta = (4 * pi / lambda) * n1 * d * cos(theta_1)
    float delta = (4.0 * pi / lambda_nm) * n1 * d_nm * c1;
    float cos_d = cos(delta);

    float r1s2 = r1s * r1s; float r2s2 = r2s * r2s;
    float Rs = (r1s2 + r2s2 + 2.0 * r1s * r2s * cos_d) / max(1.0 + r1s2 * r2s2 + 2.0 * r1s * r2s * cos_d, 1e-5);

    float r1p2 = r1p * r1p; float r2p2 = r2p * r2p;
    float Rp = (r1p2 + r2p2 + 2.0 * r1p * r2p * cos_d) / max(1.0 + r1p2 * r2p2 + 2.0 * r1p * r2p * cos_d, 1e-5);

    return clamp01(0.5 * (Rs + Rp));
}

// Evaluate RGB Airy reflectance at an optical interface for R=635nm, G=545nm, B=455nm
vec3 lens_thin_film_rgb(
    float n0_d, float abbe0,
    float n2_d, float abbe2,
    float cos_i,
    float d_nm
) {
    float rr = lens_thin_film_reflectance(lens_glass_ior(n0_d, abbe0, 635.0), lens_glass_ior(n2_d, abbe2, 635.0), cos_i, 635.0, d_nm);
    float rg = lens_thin_film_reflectance(lens_glass_ior(n0_d, abbe0, 545.0), lens_glass_ior(n2_d, abbe2, 545.0), cos_i, 545.0, d_nm);
    float rb = lens_thin_film_reflectance(lens_glass_ior(n0_d, abbe0, 455.0), lens_glass_ior(n2_d, abbe2, 455.0), cos_i, 455.0, d_nm);
    return vec3(rr, rg, rb);
}

#endif // INCLUDE_POST_PROCESSING_LENS_FLARE_COMMON
