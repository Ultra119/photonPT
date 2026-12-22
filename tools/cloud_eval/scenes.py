"""Canonical 8-scene evaluation suite for Photon cloud calibration.

Exposures are calibrated to Photon's AUTO_EXPOSURE physical radiance scale
(SUN_I=28.0 daytime, MOON_I=0.66 nighttime) so sunlit cumulus tops sit at
~0.85-0.92 sRGB, blue sky at ~0.55-0.65, and overcast rain at ~0.40-0.55.

Covers:
  1. clear_near    : clear daytime, close cumulus dome ~44 deg up (FFT sharpness, near march, dome vs base)
  2. clear_mid     : clear daytime, mid-range broken cumulus looking away from sun (3D contrast & color)
  3. clear_horizon : clear daytime, low pitch horizon view (ceiling-clip & flat-loaf test)
  4. sunset        : clear sunset, looking toward low West sun (silver lining & Bouthors handoff)
  5. rain_up       : rain/nimbostratus looking up +42 deg (ringing, radial smear, spotlight-hole test)
  6. night         : moonlit night cloud deck (preserves nocturnal atmosphere)
  7. rain_horizon  : thunderstorm facing the setting sun
  8. fly_at_base   : horizontal view 40 atmospheric metres below the shell
"""

EVAL_SCENES = [
    {
        "name": "clear_near",
        "role": "clear_near",
        "time": 244800,    # day 10, tick 4800 (broken fair-weather cumulus, sun ESE)
        "weather": "clear",
        "camera": [0.0, 96.0, 0.0, 55.0, -44.0],
        "fov": 86.0,
        "exposure": 0.18,
    },
    {
        "name": "clear_mid",
        "role": "clear_mid",
        "time": 244800,    # day 10, tick 4800, looking North (away from ESE sun)
        "weather": "clear",
        "camera": [0.0, 96.0, 0.0, 180.0, -18.0],
        "fov": 88.0,
        "exposure": 0.18,
    },
    {
        "name": "clear_horizon",
        "role": "clear_horizon",
        "time": 244800,    # day 10, tick 4800, looking WNW toward horizon
        "weather": "clear",
        "camera": [0.0, 96.0, 0.0, 115.0, -8.0],
        "fov": 90.0,
        "exposure": 0.18,
    },
    {
        "name": "sunset",
        "role": "sunset",
        "time": 252250,    # day 10, tick 12250 (low setting sun in West)
        "weather": "clear",
        "camera": [0.0, 96.0, 0.0, 90.0, -16.0],
        "fov": 90.0,
        "exposure": 0.28,
    },
    {
        "name": "rain_up",
        "role": "rain_up",
        "time": 197400,    # day 8, tick 5400 (midday rain/nimbostratus looking up)
        "weather": "rain",
        "camera": [0.0, 96.0, 0.0, 100.0, -42.0],
        "fov": 90.0,
        "exposure": 0.22,
    },
    {
        "name": "night",
        "role": "night",
        "time": 66000,     # day 2, tick 18000 (midnight, high South moon, moonlit clouds)
        "weather": "clear",
        "camera": [0.0, 96.0, 0.0, 180.0, -24.0],
        "fov": 90.0,
        "exposure": 6.0,
    },
    {
        "name": "rain_horizon",
        "role": "rain_horizon",
        "time": 252250,
        "weather": "thunder",
        "camera": [0.0, 96.0, 0.0, 90.0, -6.0],
        "fov": 90.0,
        "exposure": 0.28,
    },
    {
        "name": "fly_at_base",
        "role": "fly_at_base",
        "time": 244800,
        "weather": "clear",
        # Default pack, stage 8 in clouds.comp. One block spans 10 atmospheric metres.
        "camera": [0.0, 231.34944 - 40.0 / 10.0, 0.0, 55.0, 0.0],
        "fov": 86.0,
        "exposure": 0.18,
    },
]
