# Dynamic cloud checks

## Tuning

Edit the [weather catalogue](../../shaders/include/weather/profiles.glsl) to change the
15 blend endpoints and the thresholds between them. Each endpoint describes the
low deck, density and detail, deep convection and high ice. The
[mixer](../../shaders/include/weather/clouds.glsl) evaluates continuous weights
from the clock, temperature, moisture, wind and local precipitation. It preserves
the underlying air mass as the ground dries.

In **World → Weather**, **Convective Front Frequency** affects dry fronts.
The existing **Peak Anvil Height** scales vertical growth.

The [coverage map](../../shaders/include/sky/clouds/coverage_map.glsl) distributes
ordinary billows and isolated deep cores within a shared volume. Neighbouring
clouds sample a common [condensation level](../../shaders/include/sky/clouds/base.glsl).
The same height field feeds the camera, shadows and precipitation cutoff.
At default altitude and scale the local displacement is bounded by ±26.4 blocks.

## Visual references

Use the plate numbers printed in the [WMO International Cloud Atlas, volume II](https://cloudatlas.wmo.int/docs/wmo_407_en-v2.pdf).
Compare the distribution and relative heights across the sky.

| Conditions | Reference | What to look for |
| --- | --- | --- |
| Dry day | [WMO plate 3](https://cloudatlas.wmo.int/docs/wmo_407_en-v2.pdf#page=9) | Low, separated puffs, similar local bases and a few cirrus streaks above. |
| Organised wind | [NASA, Gulf of Alaska](https://science.nasa.gov/earth/earth-observatory/winters-end-is-written-in-the-clouds/) | Parallel streets giving way to cells with open centres. |
| Broken deck | [WMO plates 34–37](https://cloudatlas.wmo.int/docs/wmo_407_en-v2.pdf#page=39) | Layers and clumps overlap, with more than one base height. |
| Steady rain or snow | [NWS cloud gallery](https://www.weather.gov/arx/clouds) and [WMO plates 52–55](https://cloudatlas.wmo.int/docs/wmo_407_en-v2.pdf#page=57) | Thick, widespread cover with less vertical relief. |
| Strong convection | [WMO plates 155–159](https://cloudatlas.wmo.int/docs/wmo_407_en-v2.pdf#page=159) | One or a few dominant towers among ordinary cumulus. Check anvil attachment and shadow alignment. |

## Repeatable captures

[Scene definitions](../../tests/weather_scenes.json) are Minecraft world ticks
and optional vanilla weather commands. They are external test data.
The [Viewfinder runner](../../tools/weather_scenes.py) keeps the loaded pack
and current viewpoint. It saves full-size PNGs, a gallery and measured sky-map
parameters. Coverage and convection are shader inputs, not percentages of pixels.

Use a singleplayer Overworld test world with Viewfinder. Supply the original
**absolute** clock in ticks, including whole days. This example starts on day 8
at tick 1000 and runs the time-only cases.

```sh
python tools/weather_scenes.py --output weather-run --restore-time 193000
```

For precipitation, allow the world to tick. Pass the initial weather to include
the weather commands and restore its type afterwards. These commands reset
the vanilla weather timer. Wetness still decays normally. Run the same cases in
a snowy and a dry biome to check their local response.

```sh
python tools/weather_scenes.py --output wet-run --restore-time 193000 --restore-weather clear --only rain thunder clearing
```

Check **Weather** in the debug view for local and background humidity, snow
fraction, thunder, lift threshold and tower strength. Hold the viewpoint still
after a time change. Check that old silhouettes disappear, nearby bases line
up within each group, and ordinary rain does not fill the horizon with towers.
