#if !defined INCLUDE_FOG_OVERWORLD_PARAMETERS
#define INCLUDE_FOG_OVERWORLD_PARAMETERS

struct OverworldFogParameters {
    vec3 rayleigh_scattering_coeff;
    vec3 mie_scattering_coeff;
    vec3 mie_extinction_coeff;
    vec2 falloff_start;
    vec2 falloff_half_life;
};

#endif // INCLUDE_FOG_OVERWORLD_PARAMETERS
