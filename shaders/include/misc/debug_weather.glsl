#if !defined INCLUDE_MISC_DEBUG_WEATHER
#define INCLUDE_MISC_DEBUG_WEATHER

uniform int worldTime;
uniform int worldDay;
uniform float sunAngle;

uniform float rainStrength;
uniform float wetness;

uniform vec3 light_dir;
uniform vec3 sun_dir;
uniform vec3 moon_dir;

uniform float world_age;

uniform float time_sunrise;
uniform float time_noon;
uniform float time_sunset;
uniform float time_midnight;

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

uniform float desert_sandstorm;

#include "/include/weather/clouds.glsl"

void weather_value(float value) {
    text.char_pos.x = 23;
    print_float(value);
    print_line();
}

void debug_weather(inout vec3 color) {
    Weather weather = get_cloud_weather();
    CloudsParameters clouds = get_clouds_parameters();

    begin_text(ivec2(gl_FragCoord.xy) / debug_text_scale, debug_text_position);
    text.bg_col = vec4(0.0, 0.0, 0.0, 0.38);
    print((_W, _E, _A, _T, _H, _E, _R));
    print_line();
    print((_T, _e, _m, _p, _e, _r, _a, _t, _u, _r, _e));
    weather_value(weather.temperature);
    print((_A, _i, _r, _space, _h, _u, _m, _i, _d, _i, _t, _y));
    weather_value(weather.background_humidity);
    print((_L, _o, _c, _a, _l, _space, _h, _u, _m, _i, _d, _i, _t, _y));
    weather_value(get_weather().humidity);
    print((_B, _i, _o, _m, _e, _space, _t, _e, _m, _p));
    weather_value(biome_temperature);
    print((_B, _i, _o, _m, _e, _space, _r, _a, _i, _n, _f, _a, _l, _l));
    weather_value(biome_humidity);
    print((_W, _i, _n, _d));
    weather_value(weather.wind);
    print((_F, _r, _o, _n, _t, _space, _w, _a, _v, _e));
    weather_value(clouds_synoptic_front(weather, world_age));
    print((_P, _r, _e, _c, _i, _p, _i, _t, _a, _t, _i, _o, _n));
    weather_value(rainStrength);
    print((_T, _h, _u, _n, _d, _e, _r));
    weather_value(clouds_thunder_strength());
    print((_S, _n, _o, _w, _space, _f, _r, _a, _c, _t, _i, _o, _n));
    weather_value(biome_may_snow);
    print((_W, _e, _t, _n, _e, _s, _s));
    weather_value(wetness);
    print_line();
    print((_C, _L, _O, _U, _D, _S, _space));
    print_line();
    print((_C, _o, _v, _e, _r, _a, _g, _e, _space, _m, _i, _n));
    weather_value(clouds.low_shape.x);
    print((_C, _o, _v, _e, _r, _a, _g, _e, _space, _m, _a, _x));
    weather_value(clouds.low_shape.y);
    print((_S, _t, _r, _a, _t, _u, _s));
    weather_value(clouds.low_shape.z);
    print((_D, _e, _v, _e, _l, _o, _p, _m, _e, _n, _t));
    weather_value(clouds.low_shape.w);
    print((_T, _o, _w, _e, _r, _s));
    weather_value(clouds.convection.x);
    vec4 org_ice = clouds_unpack_org_ice(clouds);
    vec4 mid_wave = clouds_unpack_mid_wave(clouds);
    print((_L, _i, _f, _t, _space, _t, _h, _r, _e, _s, _h, _o, _l, _d));
    weather_value(clouds.organization.x);
    print((_C, _l, _o, _u, _d, _space, _s, _t, _r, _e, _e, _t, _s));
    weather_value(org_ice.x);
    print((_O, _p, _e, _n, _space, _c, _e, _l, _l, _s));
    weather_value(org_ice.y);
    print((_A, _l, _t, _o, _c, _u, _m, _u, _l, _u, _s));
    weather_value(mid_wave.x);
    print((_A, _n, _v, _i, _l));
    weather_value(clouds.convection.y);
    print((_C, _i, _r, _r, _u, _s));
    weather_value(clouds.high_and_rays.x);
    print((_C, _i, _r, _r, _o, _c, _u, _m, _u, _l, _u, _s));
    weather_value(clouds.high_and_rays.y);
    print((_N, _o, _c, _t, _i, _l, _u, _c, _e, _n, _t));
    weather_value(clouds.high_and_rays.z);
    print((_C, _r, _e, _p, _u, _s, _c, _u, _l, _a, _r, _space, _r, _a, _y, _s));
    weather_value(clouds.high_and_rays.w);
    end_text(color);
}

#endif // INCLUDE_MISC_DEBUG_WEATHER
