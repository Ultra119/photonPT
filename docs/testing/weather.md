# Dynamic cloud checks

## Tuning

Edit the [weather catalogue](../../shaders/include/weather/profiles.glsl) to change the
15 blend endpoints and the thresholds between them. Each endpoint describes the
low deck, density and detail, deep convection and high ice. The
[mixer](../../shaders/include/weather/clouds.glsl) evaluates continuous weights
from the clock, temperature, moisture, wind and world rain and thunder levels.
It preserves the underlying air mass as the ground dries.

**World → Weather → Regional Clouds and Biome Fog** adds persistent humidity
and temperature regions at the world XZ of each cloud column. The wind moves
clouds through these regions. Iris only supplies the biome at the player, so
these procedural boundaries can cross Minecraft biome borders. Local fog and
precipitation still use the player's surroundings. With the option off the
clouds still ignore the player's biome.

Tune the size of these regions with `cloud_region_frequency` in the catalogue.
Lower values produce larger regions. `region_dry_range` and `region_cold_range`
set their humidity and temperature transitions. `region_coverage_limit` caps
the relative change in background cover. During rain these regions blend in
the low deck of `profile_arid` and `profile_snow`. The upper deck and deep
convection share the world profile.

In **World → Weather**, **Convective Front Frequency** affects dry fronts.
The existing **Peak Anvil Height** scales vertical growth.

The [coverage map](../../shaders/include/sky/clouds/coverage_map.glsl) distributes
ordinary billows and isolated deep cores within a shared volume. Neighbouring
clouds sample a common [condensation level](../../shaders/include/sky/clouds/base.glsl).
The same height field feeds the camera, shadows and precipitation cutoff.
At default altitude and scale the local displacement is bounded by ±39.6 blocks.

In the catalogue, `rain_scud_strength` and `thunder_scud_strength` control the
fragments below the deck. `thunder_shelf_strength` controls the leading edge
of the storm and `thunder_inflow_thinning` opens up the air ahead of it.

For thunder, `thunder_bank_strength` fills gaps beneath a broad front and
`thunder_bank_drift` controls how fast this bank crosses the map relative to
individual billows. `thunder_shoulder_strength` groups rising plumes and
`thunder_lobe_drift` offsets their upper lobes in units of cloud thickness.
`thunder_base_shelter` reduces sky illumination and ground bounce in the
shadow of the storm. These controls leave the vanilla weather timer intact.

## Visual references

Use the plate numbers printed in the [WMO International Cloud Atlas, volume II](https://cloudatlas.wmo.int/docs/wmo_407_en-v2.pdf).
Compare the distribution and relative heights across the sky.

| Conditions | Reference | What to look for |
| --- | --- | --- |
| Dry day | [WMO plate 3](https://cloudatlas.wmo.int/docs/wmo_407_en-v2.pdf#page=9) | Low, separated puffs, similar local bases and a few cirrus streaks above. |
| Organised wind | [NASA, Gulf of Alaska](https://science.nasa.gov/earth/earth-observatory/winters-end-is-written-in-the-clouds/) | Parallel streets giving way to cells with open centres. |
| Broken deck | [WMO plates 34–37](https://cloudatlas.wmo.int/docs/wmo_407_en-v2.pdf#page=39) | Layers and clumps overlap, with more than one base height. |
| Steady rain or snow | [NWS cloud gallery](https://www.weather.gov/arx/clouds) and [WMO plates 52–55](https://cloudatlas.wmo.int/docs/wmo_407_en-v2.pdf#page=57) | Thick, widespread cover with less vertical relief. |
| Gust front | [NWS Skywarn](https://www.weather.gov/media/hgx/BasicSkywarn_2024.pdf#page=80) | Look along the sloping leading edge for a continuous shelf and smaller, ragged patches below. |
| Strong convection | [WMO plates 155–159](https://cloudatlas.wmo.int/docs/wmo_407_en-v2.pdf#page=159) | One or a few dominant towers among ordinary cumulus. Check anvil attachment and shadow alignment. |

## Repeatable captures

For sky-only comparisons without a running game, use the [offline runner](offline.md).
Check `tops`, `ridge` and `inside` for detached caps and repeated silhouettes,
`base` and `edge` for bright undersides, then `shelf` and `thunder` from the ground.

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
python tools/weather_scenes.py --output wet-run --restore-time 193000 --restore-weather clear --only shelf rain thunder clearing
```

For the `shelf` case, try camera XYZ (0, 75, 0), pitch −32° and yaw −105°
along the front or −60° facing it. For `rain` and `thunder` use (0, 96, 0),
pitch −32° and yaw 100°. The runner leaves the camera under your control.

For a biome boundary check, hold the world clock and precipitation steady.
Cross the border and retrace the route while tracking a cloud above a fixed
landmark. Allow for parallax. Watch for a change in the entire cloud bank
as the local debug readings change. Also check the same route near the
30,000-block camera origin shift in Iris.

Check **Weather** in the debug view for local and background humidity, snow
fraction, thunder, lift threshold and tower strength. Hold the viewpoint still
after a time change. Check that old silhouettes disappear, nearby bases line
up within each group, and ordinary rain does not fill the horizon with towers.
