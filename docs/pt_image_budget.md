# Custom-image budget per PT quality tier (reference render resolution 1920x1080)

Nominal bytes per texel, no mipmaps, relative images evaluated at the reference resolution above. Iris allows at most 16 custom images.

| PT quality tier | RTGI scale | Grid setting | Images | Voxel scene | RTGI chain | Total |
|---|---|---|---:|---:|---:|---:|
| low | 0 | 96 | 12 | 3.50 MiB | 13.84 MiB | 17.34 MiB |
| medium | 1 | 128 | 12 | 8.29 MiB | 55.37 MiB | 63.66 MiB |
| high | 1 | 256 | 14 | 33.14 MiB | 71.19 MiB | 104.33 MiB |
| ultra | 1 | 256 | 14 | 33.14 MiB | 71.19 MiB | 104.33 MiB |
| screenshot | 2 | 384 | 14 | 74.55 MiB | 284.77 MiB | 359.32 MiB |

## Debug views

Hit, reject, reset and direct emitter views allocate an extra image at the RTGI scale. The table reports the largest allocation per tier.

| Tier | Extra debug image | Count with debug |
|---|---|---:|
| low | 0.99 MiB | 13 |
| medium | 3.96 MiB | 13 |
| high | 3.96 MiB | 15 |
| ultra | 3.96 MiB | 15 |
| screenshot | 15.82 MiB | 15 |

## Per-image detail (highest tier)

| Image | Tier `screenshot` |
|---|---:|
| `voxel_img` | 72.00 MiB |
| `rtgi_history_img` | 31.64 MiB |
| `rtgi_accum_img` | 31.64 MiB |
| `rtgi_stats_even_img` | 31.64 MiB |
| `rtgi_stats_odd_img` | 31.64 MiB |
| `rtgi_guide_even_img` | 31.64 MiB |
| `rtgi_guide_odd_img` | 31.64 MiB |
| `rtgi_reservoir_even_img` | 31.64 MiB |
| `rtgi_reservoir_odd_img` | 31.64 MiB |
| `rtgi_raw_img` | 15.82 MiB |
| `rtgi_filtered_img` | 15.82 MiB |
| `rtgi_emitter_index_img` | 2.41 MiB |
| `rtgi_emitter_marks_img` | 0.14 MiB |
| `rtgi_frame_state_img` | 0.00 MiB |
| **Total** | **359.32 MiB** |
