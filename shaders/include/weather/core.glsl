#if !defined INCLUDE_WEATHER_CORE
#define INCLUDE_WEATHER_CORE

#include "/include/utility/fast_math.glsl"
#include "/include/utility/random.glsl"

uniform float day_factor;

struct Weather {
    float temperature; // [0, 1]
    float background_humidity; // air mass before local precipitation
    float humidity; // [0, 1]
    float wind; // [0, 1]
};

float weather_temperature(bool local) {
    const float temperature_variation_speed = 0.37 * golden_ratio * rcp(600.0)
        * WEATHER_TEMPERATURE_VARIATION_SPEED;
    const float random_temperature_min = 0.0;
    const float random_temperature_max = 1.0;
    const float biome_temperature_influence = 0.1;

#ifdef RANDOM_WEATHER_VARIATION
    float temperature = mix(
        random_temperature_min,
        random_temperature_max,
        noise_1d(world_age * temperature_variation_speed + 2.5)
    );
#else
    float temperature = 0.5;
#endif

    // Time-of-day-based variation

    temperature -= 0.2 * time_sunrise + 0.2 * time_midnight;

    // Biome-based variation

#ifdef BIOME_WEATHER_VARIATION
    if (local) {
        temperature *= 1.0 + (biome_temperature - 0.6) * biome_temperature_influence;
    }
#endif

    // User adjustment

    temperature += WEATHER_TEMPERATURE_BIAS;

    return clamp01(temperature);
}

float weather_background_humidity(bool local) {
    const float humidity_variation_speed
        = 0.37 * golden_ratio * rcp(600.0) * WEATHER_HUMIDITY_VARIATION_SPEED;
    const float random_humidity_min = 0.2;
    const float random_humidity_max = 0.8;
    const float biome_humidity_influence = 0.1;

#ifdef RANDOM_WEATHER_VARIATION
    float humidity = mix(
        random_humidity_min,
        random_humidity_max,
        noise_1d(world_age * humidity_variation_speed + 46.618)
    );
#else
    float humidity = 0.5;
#endif

    // Biome-based variation

#ifdef BIOME_WEATHER_VARIATION
    if (local) {
        humidity *= 1.0 + (biome_humidity + 0.2) * biome_humidity_influence;
    }
#endif

    // User adjustment

    humidity += WEATHER_HUMIDITY_BIAS;

    return clamp01(humidity);
}

float weather_wind(bool local) {
    const float wind_variation_speed
        = 0.5 * golden_ratio * rcp(600.0) * WEATHER_WIND_VARIATION_SPEED;
    const float random_wind_min = 0.0;
    const float random_wind_max = 1.0;

#ifdef RANDOM_WEATHER_VARIATION
    float wind = mix(
        random_wind_min,
        random_wind_max,
        noise_1d(world_age * wind_variation_speed + 83.236)
    );
#else
    float wind = 0.5;
#endif

    // Weather-based variation (clouds use rainStrength so real-time wetness decay never shifts frozen clouds)

    wind += 0.33 * (local ? wetness : rainStrength);

    // User adjustment

    wind += WEATHER_WIND_BIAS;

    return clamp01(wind);
}

float weather_wind() { return weather_wind(true); }

Weather get_weather(bool local) {
    Weather weather;

    weather.temperature = weather_temperature(local);
    weather.background_humidity = weather_background_humidity(local);
    // Wet surfaces affect the local fog and condensation level. Keep the
    // background air mass available while the ground dries after a shower.
    weather.humidity = clamp01(weather.background_humidity + (local ? wetness : rainStrength));
    weather.wind = weather_wind(local);

    return weather;
}

// Iris reports the biome at the player. Only near-ground effects such as
// fog may apply that reading to the entire view. Clouds use a common air
// mass and sample regional conditions at the column being evaluated.
Weather get_weather() { return get_weather(true); }
Weather get_cloud_weather() { return get_weather(false); }

float clouds_base_altitude(Weather weather, float rain) {
    // Lifting condensation level tracks the background air mass so rain and
    // ground wetness do not pull the cloud deck down toward the terrain.
    float humidity = smoothstep(0.22, 0.96, weather.background_humidity);
    float level = mix(1.22, 0.78, humidity)
        + 0.08 * (weather.temperature - 0.5);
    return CLOUDS_VOLUMETRIC_ALTITUDE * level;
}

#endif // INCLUDE_WEATHER_CORE
