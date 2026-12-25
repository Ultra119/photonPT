#ifndef INCLUDE_SKY_HORIZON
#define INCLUDE_SKY_HORIZON

// Blend empty rays and the air in front of distant clouds towards the
// same horizon radiance. A lower observer sees a wider band of wet air.
float horizon_mist_weight(float mu, float overcast, float viewer_alt) {
    float below = 1.0 - smoothstep(0.70, 1.15, viewer_alt / CLOUDS_VOLUMETRIC_ALTITUDE);
    float deck = max(smoothstep(0.50, 0.85, overcast), rainStrength);
    return below * deck * (1.0 - smoothstep(0.025, 0.15, mu));
}

#endif
