# Custom-image budget per PT quality tier (reference render resolution 1920x1080)

Nominal bytes per texel, no mipmaps, relative images evaluated at the reference resolution above. Iris allows at most 16 custom images.

| PT quality tier | RTGI scale | Grid setting | Images | Voxel scene | RTGI chain | Total |
|---|---|---|---:|---:|---:|---:|
| low | 1 | 96 | 13 | 3.50 MiB | 59.33 MiB | 62.82 MiB |
| medium | 1 | 128 | 15 | 8.29 MiB | 75.15 MiB | 83.43 MiB |
| high | 1 | 256 | 15 | 33.14 MiB | 75.15 MiB | 108.28 MiB |
| ultra | 2 | 256 | 15 | 33.14 MiB | 300.59 MiB | 333.72 MiB |
| extreme | 2 | 384 | 15 | 74.55 MiB | 300.59 MiB | 375.14 MiB |

## Debug views

Hit, reject, reset and direct emitter views allocate an extra image at the RTGI scale. The table reports the largest allocation per tier.

| Tier | Extra debug image | Count with debug |
|---|---|---:|
| low | 3.96 MiB | 14 |
| medium | 3.96 MiB | 16 |
| high | 3.96 MiB | 16 |
| ultra | 15.82 MiB | 16 |
| extreme | 15.82 MiB | 16 |

## Per-image detail (highest tier)

| Image | Tier `extreme` |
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
| `rtgi_filter_inter_img` | 15.82 MiB |
| `rtgi_emitter_index_img` | 2.41 MiB |
| `rtgi_emitter_marks_img` | 0.14 MiB |
| `rtgi_frame_state_img` | 0.00 MiB |
| **Total** | **375.14 MiB** |
