<h1 align="center">Photon PT</h1>

<p align="center">A path-traced fork of Photon Shaders for Minecraft (Iris) by <a href="https://github.com/Ultra119">@Ultra119</a></p>

![Screenshot](docs/images/image.png)

> Based on [Photon Shaders](https://github.com/sixthsurge/photon) by [SixthSurge](https://github.com/sixthsurge).  
> Brings real-time path-traced lighting, shadows, reflections, and clouds to Photon while keeping its signature atmosphere and smooth gameplay.

## Features

- **Path-Traced Lighting:** Realistic bounce lighting, colored block lights, and natural skylight in caves and interiors
- **Path-Traced Shadows:** Soft sun & moon shadows, colored light through stained glass, and dynamic cloud shadows
- **Path-Traced Reflections:** Crisp, textured reflections on water, mirrors, metals, and polished blocks
- **Path-Traced Clouds & Volumetric Fog:** Realistic multi-layered clouds, sunbeams, and glowing fog around torches and lanterns
- **Vulkan & Instant Settings:** Runs significantly faster on **Iris 26.4+ Vulkan** with instant slider changes (no shader reload), while still supporting **Iris 1.8+ OpenGL**
- **No RTX Required:** Works on any modern NVIDIA, AMD, or Intel GPU

## Quality Presets & Recommended GPUs (1080p @ 60 FPS)

| Preset | Best For | Recommended GPU (NVIDIA / AMD / Intel) | VRAM |
|---|---|---|---|
| **Low** | Maximum FPS / budget GPUs | GTX 1660 · RX 6500 XT · RTX 3050 · Arc A580 | 4 GB+ |
| **Medium** | Balanced visuals & FPS | RTX 2060 · RX 6600 · Arc A580 | 4–6 GB |
| **High** | Everyday gameplay *(default)* | RTX 3060 / 4060 · RX 6600 XT / 7600 · Arc B580 | 6 GB+ |
| **Ultra** | Maximum gameplay quality | RTX 3060 Ti / 4060 Ti · RX 6700 XT · Arc B580 | 6 GB+ |
| **Screenshot** | Still shots *(not for gameplay)* | Any 6–8 GB+ GPU *(~10 FPS on RX 6800 XT / RTX 4070)* | 8 GB+ |

*Expect ~20–25% lower FPS on OpenGL. For 1440p 60 FPS on `High`/`Ultra`, aim for RTX 4070 / RX 6800 XT / RX 7800 XT or higher.*

## Installation

1. Install [Iris Shaders](https://irisshaders.dev/download) (**Iris 26.4+ with Vulkan** recommended for best FPS; **Iris 1.8+ OpenGL** also works).
2. Download the latest archive from [GitHub](https://github.com/Ultra119/photon) and place it in `.minecraft/shaderpacks`.
3. Select **Photon PT** in `Video Settings → Shader Packs`.

## Requirements

- **Loader:** **Iris** only (**OptiFine is not supported**)
- **Mods supported:** [Distant Horizons](https://modrinth.com/mod/distanthorizons), [Voxy](https://modrinth.com/mod/voxy)
- **macOS:** Not supported on OpenGL; Vulkan (Iris 26.4+) is untested

*Tips:*
- *Use **Iris 26.4+ Vulkan** if available — it's notably faster and smoother than OpenGL on most GPUs.*
- *On older GPUs (GTX 10-series, RX 400/500), switch to **OpenGL** if you run into Vulkan driver issues.*
- *Turn on **TAAU** (upscaling) or drop a preset tier for extra FPS on weaker GPUs, integrated graphics (e.g. Radeon 780M), or 1440p/4K displays.*

## Credits & Acknowledgments

### Techniques, Snippets & Assets
- **[EminGT](https://github.com/EminGT)** ([Complementary Reimagined](https://www.complementary.dev/shaders/)) — Shadow bias method and Fancy Nether Portal effect inspiration
- **[Jessie](https://github.com/Jessie-LC)** — Hardcoded labPBR metal `f0`/`f82` values, atmosphere ozone distribution, multiple-scattering approximations, and GLSL packing/utility snippets
- **[DrDesten](https://github.com/DrDesten)** — SSR depth tolerance calculation and approximate linear depth
- **[Euphoria Patches](https://www.euphoriapatches.com/)** — Block/foliage metadata references
- **[Eric Bruneton](https://ebruneton.github.io/precomputed_atmospheric_scattering/)** — Precomputed atmospheric scattering mapping functions
- **[Sébastien Hillaire](https://sebh.github.io/publications/egsr2020.pdf)** — Sky-view LUT projection (EGSR 2020)
- **[Sledgehammer Games](https://www.sledgehammergames.com/)** — Bloom downsampling/upsampling filter ([Next Generation Post Processing in Call of Duty: Advanced Warfare](http://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare))
- **[AMD FidelityFX CAS](https://github.com/GPUOpen-Effects/FidelityFX-CAS)** & **[Timothy Lottes](https://gpuopen.com/wp-content/uploads/2016/03/GdcVdrLottes.pdf)** — Contrast-Adaptive Sharpening and Lottes tonemapper
- **[ACES](https://github.com/ampas/aces-dev)** & **[MJP (BakingLab)](https://github.com/TheRealMJP/BakingLab)** — ACES tonemapping and Catmull-Rom bicubic filtering
- **Path-Tracing & Sampling Research** — ReSTIR DI & ReSTIR GI (Bitterli et al. 2020; Ouyang et al. 2021; Lin et al. 2022), Spatiotemporal Blue Noise (Wolfe et al., NVIDIA Research), and Kulla–Conty multi-scattering specular energy compensation
- **Volumetric Clouds Research & Assets** — Guerrilla Games / Andrew Schneider (*Horizon Zero Dawn* GPU Pro 7, *Nubis 2017*, *Nubis Evolved*, *Nubis³* `NubisVoxelCloudNoise` & profile LUTs), Fredrik Häggström (anvil shaping), Jendersie & d'Eon (2023 HG+Draine droplet phase), Sigg & Hadwiger (GPU Gems 2 tricubic B-spline filtering), UCLA-LES (adiabatic LWC calibration), and Takram (`three-geospatial`) / `pmndrs/clouds` open-source cloud research references
- **[Moments in Graphics](http://momentsingraphics.de/)** — Blue noise texture
- **[NASA Scientific Visualization Studio](https://svs.gsfc.nasa.gov/4851)** — Night-sky galaxy texture
- **Thanks to Claude, GPT, Gemini, Copilot, Kimi, GLM, DeepSeek, Grok, Qwen, Llama, and Mistral**

## License

This fork is distributed under the original Photon Shaders License Agreement. See [LICENSE](LICENSE) for full terms and copyright notice (`Copyright © 2021-2025 Benjamin Stott ("SixthSurge")`).
