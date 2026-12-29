# Исследование и план внедрения фич Iris 26.4 (Vulkan / SPIR-V 1.5 / Realtime Settings) в Photon PT

**Дата:** 2026-12-27  
**База исследования Iris:** локальный репозиторий `/home/ultra119/Desktop/minecraft/mods_src/Iris`, ветка `26.4` (`82c5f0ad2`, 23.12.2026)  
**База исследования Photon:** ветка `copy-arena` (`6f7e518`)  
**Ключевой вопрос:** сначала **нормально завести Photon в Iris 26.4 + Sodium Vulkan** (без крашей, без ошибок SPIR-V и без просадки до 2 FPS), затем повсеместно внедрить реальные возможности Iris 26.4 во все подсистемы Photon (облака, RTGI/ReSTIR, PT-тени, PT-отражения, 3D Froxel Fog, пост-обработка, настройки) и выбрать стратегию совместимости — **Вариант A (Iris 1.8+ и 26.4+)** или **Вариант B (только Iris 26.4+)** без блоата.

---

## 0. Этап 0 (ПЕРВЫМ ДЕЛОМ): Завод Photon в Sodium Vulkan и разбор разницы FPS

### 0.0. Зафиксированный живой замер и итог Этапа 0–2 (2026-12-27, Iris `26.4` + Sodium Vulkan)
Шейдерпак завёлся на Vulkan без ошибок SPIR-V, **все Vulkan-специфичные боттлнеки изолированы и устранены**, и Vulkan **обогнал OpenGL на +28%** (`99 → 127 FPS`) на той же сцене!

| Бэкенд / этап | Ясная сцена (in-game) | Замер под Viewfinder (дождь, `1920×1006`, `INFO=3`, `shadowDistance=192`, `2400 MHz`) | Разница |
|---|---:|---:|---:|
| **OpenGL (база)** | `99 FPS` (`10.10 ms`) | — | база |
| **Vulkan до фиксов (`6f7e518`)** | `72 FPS` (`13.89 ms`) | `14.879 ms` (`67.2 FPS`, `rec=11.94`, `unrec=2.94`) | `+3.79 ms` vs OpenGL |
| **Vulkan после фиксов (`4fb965d`)** | **`127 FPS` (`~7.87 ms`)** *(без фокуса `8.40 ms` / `119.1 FPS`)* | **`10.752 ms` (`93.0 FPS`, ±0.011, `rec=8.00`, `unrec=2.76`)** | **`-4.127 ms` (`+38.4%`) vs старт Vulkan; `+28%` быстрее OpenGL!** |

**Доказанные реальные причины просадки Vulkan vs OpenGL (проверено через `VK_KHR_pipeline_executable_properties` RADV ACO + `spirv-dis` + `spirv-opt` бисекцию):**
1. **Главная причина #1 (`-2.91 ms`): `const`-массивы → клонирование `OpVariable Function` на стек (Scratch) в SPIR-V/RADV (`8fae7d9`).**
   - В OpenGL `radeonsi` выносил файловые `const`-массивы в read-only константы (`0` scratch). В Vulkan `shaderc` создавал отдельную стековую копию на каждый инлайн: `deferred4_a` получил **55 КБ scratch и 576 `scratch_store` на КАЖДЫЙ пиксель 1080p (даже при early-out)** (`1.938 → 0.137 ms`), `deferred1_a` — **85 КБ scratch (41× OpenGL)** и 237 VGPR-спиллов, `deferred1_c/d` — по 18 КБ scratch, `deferred4.fsh` — 8 копий `rainbow_colors_lab[9]`.
   - Заменены на bit-packed / `switch` / битовую математику (`light_colors.glsl`, `rainbow.glsl`, `checkerboard.glsl`).
2. **Главная причина #2 (`-1.02 ms`): `spirv-opt --ssa-rewrite` (внутри `shaderc -O`) создавал 16–21 циклических `OpUndef OpPhi` на `out`-параметрах внутри DDA-циклов и 1-итерационном `for (r < 1 && valid_batch)` (`8fae7d9`).**
   - `RAW (-O0)` имел те же VGPR, что OpenGL (`128`/`160`), но `--ssa-rewrite` взрывал их на `+48..+96 VGPR` в `deferred1_a/b/d/e`, `deferred3_e`, `deferred4_a`.
   - Перевод `voxel_box_interval` / `voxel_box_hit` / `voxel_stair_hit` / `voxel_shape_hit` / `voxel_sun_box_hit` на возврат по значению (`vec4`/`vec2`) + `uvec4` в `rtgi_restir_spatial.csh` + `if (valid_batch)` для `RTGI_RAY_COUNT == 1` полностью обнулили Scratch (`0 B`) и VGPR-спиллы (`0`) во всём паке и дали VGPR **ниже, чем на OpenGL** (`deferred4_a 128`, `deferred1_e 128`, `deferred1_c 96`, `deferred1_b 96`, `deferred3_e 96`, `deferred1_a 192`).
3. **Опровергнутые гипотезы (`V1` Bloom & `V3` Clear):**
   - `Clear textures` (67 МБ 3D `r32ui`) стоит всего **`0.220 ms`**.
   - Прямая ABA-абляция `BLOOM=true` vs `BLOOM=false` на Vulkan показала: **все 14 FBO-проходов Bloom (`composite5..18`) целиком стоят всего `0.05–0.06 ms`** (`8.394 → 8.349 ms`, `unrec 2.479 → 2.421 ms`). Переписывание в Compute Bloom (T7) сейчас не имеет смысла (потолок `< 0.03 ms`).
4. **Уже внедрены фичи Iris 26.4 (Вариант A, коммиты `f80b08f`, `fff032b`, `4fb965d`):**
   - `HAS_HW_CUSTOM_LINEAR` (`24 → 3 textureLod` для `cloud_light_a_sampler`, `12 → 3 textureLod` для `cloud_profile_lut`).
   - `HAS_F16` (`GL_EXT_shader_explicit_arithmetic_types_float16`) в `troposphere.glsl` (`deferred2_c`: `144 → 128 VGPR / 8W`, `1.52 → 1.41 ms`) и `path_trace.glsl`.
   - `HAS_SUBGROUP` (`subgroupAny` в `pt_refl_temporal.csh` `0.056 → 0.040 ms`; `subgroupBallot` в `rtgi_emitter_index.csh`).
   - `shaders/realtime.properties` (57 мгновенных слайдеров без перезагрузки; горячие `CLOUDS_*` исключены, т.к. возвращали `deferred2_c` в `144 VGPR` на `+0.12 ms`).
   - Фикс B1 (`pt_refl_trace.csh` `INFO >= 4`), гейтинг occupancy-атомиков `8..17` на `INFO >= 4` и скип перезаписи gbuffer-слотов в `voxel_face_cache.glsl`.

**Итоги Этапа 3 (коммиты `b6ccb06`, `2729828`, все 5 пресетов проверены на живом Vulkan с `0` ошибок):**
- Проход по всем пресетам на RX 6800 XT (`1920×1006`, `2400 MHz`, `tools/vulkan/vk_bench_profiles.py`): **`low` `4.48 ms` (`223 FPS`)**, **`medium` `5.91 ms` (`169 FPS`)**, **`high` `8.55 ms` (`117 FPS`)**, **`ultra` `9.53 ms` (`105 FPS`)**, **`screenshot` `91.7 ms` (`10.9 FPS`)**.
- За счёт `shadow.culling = reversed` (`SafeZoneCullingFrustum`) + динамического `voxelDistance` + single-exit FP16 DDA (`deferred1_a 192→160 VGPR`, `deferred4_a 128→112 VGPR`) снято ещё **`-0.89 ms`** (`9.906 → 9.017 ms` на тестовой сцене).
- **Что осталось на следующие сессии:**
  1. **Проверка OpenGL-бэкенда (Iris 1.8+ / 26.4 GL) в живой игре:** убедиться в отсутствии регрессий и сравнить FPS после `shadow.culling = reversed` и single-exit DDA.
  2. **Качественные треки (`AUDIT_AND_NEXT_PLAN.md`):** `Q1` (vanilla glossy metadata в `bufferObject.7`), `Q2` (stained glass over water `colortex2`), `Q3` (PT Refl ↔ SSR шов `48–56 м`), `U3` (`colortex4` 1:1 sky/cloud parity), `Q5` (динамические тени игрока и энтити под локальными источниками света).
  3. **Будущее (Вариант B2 — только после стабилизации 26.4+):** нативные `f16vec4`/`uint8_t` SSBO и удаление OpenGL `#else`-веток.

### 0.1. Почему раньше было «2 FPS» — и что из этого уже починили в Iris 26.4
В старых сборках Iris/RenderPearl Vulkan (до октября–декабря 2026) 2–5 FPS на тяжёлых паках вызывали сразу несколько проблем самого Iris, которые в актуальном `origin/26.4` (`82c5f0ad2`) уже переписаны:
1. **Переписан `VulkanSamplerHeap` (`98a658292`)** — глобальный `UPDATE_AFTER_BIND` heap + `VulkanPushConstants` вместо пересоздания/обновления дескрипторных сетов и UBO на каждый draw-вызов Sodium.
2. **Добавлены `VulkanPipelineLibraries` (`VK_EXT_graphics_pipeline_library`) + многопоточный `VulkanShaderCache`** — убраны жёсткие статтеры/перекомпиляции пайплайнов на главном потоке.
3. **Добавлен батчинг очисток `VulkanTextureState`** — очистка `colortex*` вклеивается в `LOAD_OP_CLEAR` первого render pass.
4. **Добавлен AMD Vulkan workaround (`b29f12d1e`, `MixinVulkanDevice.java`)** + защита от циклов краша `IrisVKProtection` (`2337cad30`).

### 0.2. Что в Photon + Iris 26.4 + Sodium Vulkan всё ещё может ронять FPS или ломать запуск ПРЯМО СЕЙЧАС
По прямому аудиту кода `Iris 26.4` и `Photon` выявлено **6 конкретных Vulkan-опасных мест**:

| # | Подозреваемый в Photon / Iris 26.4 | Где в коде | Почему это бьёт именно по Sodium Vulkan | Как чиним / проверяем на Этапе 0 |
|---|---|---|---|---|
| **V1** | **Шторм глобальных барьеров (`VulkanSynchronization.java`) × 109 проходов Photon** | `Iris/.../VulkanSynchronization.java:21-38`, `VulkanComputePipeline.java:161`; Photon `world0`: **43 `.csh` + 66 `.fsh`** | В Iris 26.4 `VulkanSynchronization.sync()` накапливает `writerStages \|=` / `readerStages \|=` (не сбрасывая) и на **каждый** compute dispatch и render pass вставляет полный `vkCmdPipelineBarrier2KHR` (`allowConcurrentCompute` на Vulkan игнорируется!). В Photon одни только `prepare1_b..g` (6 пустых warm-dispatch'ей облаков) и `composite5..18` (14 отдельных Bloom FBO) плодят **~20 лишних полных сливов GPU-конвейера каждый кадр**! | 1) Убедиться, что `composite5..18` не дробят кадр в 2 FPS; в приоритет перевести **T7 Compute Bloom (2–3 dispatch вместо 14 render pass)**. 2) Для `prepare1_b..g` проверить стоимость 6 пустых барьеров на Vulkan (при необходимости сократить число warm-пасов/объединить). |
| **V2** | **Vertex-Shader атомики по 3D-текстурам и SSBO в Sodium Terrain + Shadow** | `shaders/program/shadow.vsh`, `gbuffers_all_solid.vsh`, `voxel_update.glsl` (`imageAtomicMax`/`CompSwap`/`Or` на 3 `image*`), `voxel_face_cache.glsl` (`atomicCompSwap`/`Max` на `bufferObject.7`) | Sodium рисует сотни тысяч квадов через `multiDrawIndexed`; Photon делает random-access `imageAtomic*` + SSBO `atomic*` прямо из **Vertex Shader** (`vertexPipelineStoresAndAtomics`). На Vulkan/RADV это значительно тяжелее, чем на OpenGL, и может уводить GPU в жёсткую сериализацию VS-волн (особенно в `Shadow Terrain solid`!). | 1) Сразу внедрить фиксы из `AUDIT_AND_NEXT_PLAN.md`: выключить запись occupancy-битов `8..17` в `rtgi_emitter_marks_img` на `INFO < 4` и пропускать повторную запись `voxel_face_cache` в `shadow.vsh` поверх gbuffer-слотов. 2) На тесте в Vulkan сделать A/B с временно отключённой вокселизацией в VS, чтобы измерить её чистую цену в мс. |
| **V3** | **Очистка двух 3D `R32UI` воксельных текстур (67 МБ) через `vkCmdClearColorImage` каждый кадр** | `shaders/shaders.properties:494-495` (`voxel_img` + `voxel_shape_img` `256×128×256`, `clear = true`), `Iris/.../VulkanImage.java:149` | На `256×128×256` это 67 МБ (`384×128×384` = 150 МБ!) в `VK_IMAGE_LAYOUT_GENERAL` с полным барьером `CLEAR_BIT` каждый кадр; плюс `colortex0..15` в Photon не имеют явных `colortexNClear = false`. | Проставить `colortexNClear = false` везде, где буфер полностью перезаписывается; на Vulkan замерить стоимость `RT_CLIPMAP_SIZE=128` vs `256` (проверить, не упирается ли `vkCmdClearColorImage` на 3D `r32ui` в драйверный slow-path RADV). |
| **V4** | **Жёсткий лимит varying-компонентов (`VulkanShaderInterface.java`)** | `d0_sky_map.vsh` (**18 vec4 = 72 comp**), `gbuffers_all_translucent.vsh` с `POM` (**19 vec4 = 76 comp**) | Iris 26.4 прогоняет каждый не-compute SPIR-V через `SPIRV-Cross` валидатор (`VulkanShaderInterface.validate`). На Linux RADV (лимит 128 comp) пройдёт, но на устройствах/драйверах с лимитом 64 comp (`MoltenVK`/строгие драйверы) упадёт с исключением при загрузке пака. | Проверить все `*.vsh` на количество локаций; при необходимости перенести `CloudsParameters` / `OverworldFogParameters` в `d0_sky_map` в SSBO (как уже сделано в `d1_clouds_setup.csh`!). |
| **V5** | **Совместимость GLSL → SPIR-V 1.5 (`VulkanShaderPatcher` + `shaderc`)** | Все 109+ программ (`world0`, `world-1`, `world1`), `clrwl_*`, `dh_*`, `voxy.json` | Любая ошибка `glsl-transformer` или `shaderc` (неявное приведение типов, `compatibility`-конструкции, конфликт типов uniform между `.vsh`/`.fsh`, push-constants > 128 байт) либо не загрузит пак, либо сбросит программу на fallback. | Прогнать весь пак через новый `tools/shadercheck/check.py --vulkan` (`glslangValidator -V --target-env vulkan1.2`) **до** запуска Minecraft 26.4. |
| **V6** | **Окружение Linux/AMD (RADV vs AMDVLK) и `gl_VertexIndex` в Sodium** | `MixinVulkanDevice.java`, `VulkanResourceTransformer.java:455` (`gl_VertexID → gl_VertexIndex`), `shadow.vsh` `(gl_VertexID & 3) == 0` | 1) На Linux убедиться, что используется **Mesa RADV**, а не AMDVLK (на AMDVLK `imageAtomic*` в VS и 40+ compute-пасов часто проваливаются в единицы FPS). 2) Проверить, что в Sodium Vulkan `gl_VertexIndex & 3 == 0` действительно попадает ровно 1 раз на квад (а не пропускает/дублирует вокселизацию из-за `firstVertex` смещения в буфере региона). | 1) Проверить `VK_ICD_FILENAMES` / лог Iris (RADV + актуальная Mesa). 2) В игре проверить `GI_DEBUG` / вид воксельной сетки на отсутствие дыр в `voxel_img`. |

### 0.3. Чеклист быстрого завода и бисекции FPS в Sodium Vulkan (15–30 минут)
1. **Офлайн pre-flight (без запуска игры):**
   - Добавить в `tools/shadercheck/check.py` режим `--vulkan` (`glslangValidator -V --target-env vulkan1.2 --auto-map-bindings --auto-map-locations`) и прогнать все `world0`/`world-1`/`world1` программы. Починить 100% ошибок компиляции.
2. **Базовый запуск в Minecraft 26.4 + Sodium 0.9.3+ + Iris `26.4`:**
   - Включить Vulkan (`preferredGraphicsBackend:"vulkan"`), убедиться в логе, что выбрана RX 6800 XT (Mesa RADV) и нет `iris_vkcrash`.
   - Замерить **базовый FPS без шейдеров** (контроль, что сам Sodium Vulkan работает штатно).
   - Загрузить Photon на **`profile.low`** (простейший конфиг: `RT_CLIPMAP_SIZE=96`, `PT_BOUNCES=1`, `!RTGI_RESTIR_*`, `!VL`, `!PT_REFLECTIONS`, `CLOUDS_PT_BOUNCES=1`), проверить лог Iris на `0` ошибок / `0` warning-фоллбеков и зафиксировать FPS.
   - Переключить на **`profile.high`** и **`profile.ultra`**, зафиксировать FPS и GPU-загрузку (`sclk`, `power1_average`).
3. **Если снова «2 FPS» (или < 40% от OpenGL FPS) — быстрая 4-шаговая бисекция:**
   - **Шаг 1:** Отключить `voxel_update` в `shadow.vsh` и `gbuffers_all_solid.vsh` → если FPS взлетел в 5–10×, виноваты **VS-атомики (V2)** (переносим/урезаем VS-записи или переносим часть вокселизации в compute).
   - **Шаг 2:** Поставить `RT_CLIPMAP_SIZE=64` и `clear = false` на `voxel_img` → если FPS резко вырос, виноват **`vkCmdClearColorImage` 3D (V3)**.
   - **Шаг 3:** Временно отключить `deferred_a..h` + `deferred1_a..f` + `prepare1_a..m` → отделяем **барьерный шторм compute (V1)** от графических проходов.
   - **Шаг 4:** Временно отключить `composite5..18` (Bloom) → измеряем цену 14 отдельных FBO render pass + 14 барьеров (V1).
4. **Проверка корректности картинки на Vulkan:**
   - Проверить воксели (`voxel_img` через debug view — тест `gl_VertexIndex & 3`), тени (`PT_SHADOWS`), облака (нет ли артефактов на `cloud_profile_lut` / `cloud_light_a`), воду, отражения, `0 NaN/Inf` и `0` ошибок в логе Iris.

Только после того, как **Этап 0** пройден (Photon стабильно работает в Sodium Vulkan со сравнимым или лучшим FPS относительно OpenGL), переходим к внедрению фич 26.4 ниже.

---

## 1. Что РЕАЛЬНО даёт Iris 26.4 (проверено по исходникам Iris)

### 1.1. Что доступно и работает уже сейчас
| Фича Iris 26.4 | Где реализовано в Iris | Как определяется в шейдере | Реальная польза для Photon |
|---|---|---|---|
| **Vulkan 1.2 + SPIR-V 1.5 (`shaderc -O`)** | `VulkanShaderCompiler.java`, `VulkanShaderCache.java` | `#ifdef IRIS_VULKAN`, `MC_GLSL_VERSION 450`, `MC_GL_VERSION 0` | Многопоточная компиляция, кэш SPIR-V 64 МБ + `VkPipelineLibrary`, `VulkanSamplerHeap` (update-after-bind), низкий CPU overhead, нет OpenGL-заиканий при смене стейтов |
| **Нативный FP16 + 16/8-bit SSBO** | `VulkanShaderFeatures.java:31-42` (`shaderFloat16`, `shaderInt16`, `shaderInt8`, `storageBuffer16BitAccess`, `storageBuffer8BitAccess`) | `#ifdef IRIS_VULKAN` + `#ifdef MC_GL_EXT_shader_explicit_arithmetic_types_float16` и `MC_GL_EXT_shader_16bit_storage` / `8bit_storage` | **2× packed FP16 ALU** на RDNA2/3/4 & RTX, **снижение VGPR** в тяжёлых PT-проходах (`deferred1_a` 256 VGPR + 99 spills, `deferred1_d/e` 160 VGPR, `deferred2_c` 128 VGPR), замена 85 ручных `packHalf2x16`/`unpackHalf2x16` на нативные `f16vec4`/`uint8_t`/`uint16_t` в SSBO |
| **Subgroup-операции + Extended Types + Partitioned** | `VulkanShaderFeatures.java:41,47-58`, `VulkanColorMipmaps.java` | `MC_GL_KHR_shader_subgroup_vote` / `_ballot` / `_arithmetic` / `_shuffle` / `_quad` | Замена `shared`-тайлов `4×8` (ровно 1 Wave32!) и `barrier()` на регистровый `subgroupShuffle` (0 LDS-задержек), быстрый `subgroupAll`/`subgroupAny` для пропуска пустых тайлов, `subgroupAdd`/`subgroupBallot` в редукциях эмиттеров |
| **Compute Shader Derivatives** | `VulkanShaderFeatures.java:46-56` (`VK_KHR_compute_shader_derivatives` / `VK_NV_compute_shader_derivatives`) | `MC_GL_KHR_compute_shader_derivatives` | Аппаратный `texture()` с автоматическими мипмапами/градиентами прямо внутри compute-проходов (`d1_clouds.csh`, `rtgi_trace.csh`, `pt_refl_trace.csh`) |
| **Аппаратная линейная фильтрация `image.*` и raw `.dat`** | `IrisSamplers.java:256` (non-int `image.*` → `GlSampler.LINEAR`), `RawTexture.java:27-28` (`.dat` уважает `.mcmeta` `blur`/`clamp`!) | `#ifdef IRIS_VULKAN` (или `IRIS_VERSION >= ...`) | **Огромная победа в облаках:** замена 24 ручных `texelFetch` в `sample_fine_light_volume()` и `sample_coarse_img_trilinear()` на 3 аппаратных `textureLod`, и замена 12 ручных `texelFetch` в `hzd_lut_{r,g,b}` на 1–3 аппаратных `textureLod`! |
| **Realtime Settings (`realtime.properties`)** | `RealtimeSettings.java`, `ShaderPack.java:332-340` (работает и на GL, и на Vulkan, и с `voxy.json`!) | Файл `shaders/realtime.properties` (`NAME = float|int|bool`) | **141 из 160** числовых слайдеров Photon (`settings.glsl`) можно крутить в меню **мгновенно без перезагрузки шейдера** (и ещё 8 с числовыми `#if` — без перезагрузки пока не пересечён порог). На старом Iris 1.8 файл просто игнорируется! |
| **`MAX_COLOR_BUFFERS = 32`** | `IrisLimits.java:18` | `MAX_COLOR_BUFFERS` | Потенциальная разгрузка перегруженных `colortex0..15` (но сам комментарий Iris предупреждает, что >16 пока аллоцирует лишнюю память до внедрения lazy-allocation) |
| **Относительные SSBO (`bufferObject.N = stride true sx sy`)** | `ShaderProperties.java:432-455` | Уже используется в Photon (`bufferObject.0/2/3/8`) | Полная совместимость в 26.4 |

### 1.2. Что в Iris 26.4 **НЕДОСТУПНО** (не рассчитывать на это!)
1. **Нет загрузки пользовательского `.spv` (precompiled SPIR-V).** Iris всегда парсит GLSL через `glsl-transformer` → `VulkanShaderPatcher` (переписывает сэмплеры/SSBO на `VulkanHeapLayout` `set = 0`) → компилирует в SPIR-V 1.5 сам через `shaderc`. «Перевести часть шейдера на сырой SPIR-V» напрямую невозможно — пишем на **Vulkan-чистом GLSL 450 + SPIR-V-ориентированных расширениях**.
2. **Нет аппаратного Ray Tracing (`VK_KHR_ray_tracing_pipeline`, `VK_KHR_ray_query`, BLAS/TLAS).** Несмотря на наличие строк `GL_EXT_ray_query`/`GL_EXT_ray_tracing` в автосгенерированном списке `VulkanShaderExtensions.java`, ни одно RT-расширение **не включается** на `VkDevice` в `VulkanShaderFeatures.java` / `MixinVulkanFeatureSets.java`, и геометрия мира в BVH не строится. Воксельный DDA (`voxel_img`) остаётся основным ускорителем лучей.
3. **Лимит `image.*` в парсере `ShaderProperties.java:561` всё ещё жёстко 16** (хотя в `VulkanHeapLayout` уже выделено 128 слотов storage images). Поэтому инвариант `<= 16 image.*` сохраняется в обоих вариантах.
4. **Жёсткий лимит push constants (`VulkanPushConstants.MAX_SIZE = 128` байт)** для per-draw uniform'ов (не frame uniform'ов) + строгий валидатор `VulkanShaderInterface.java` по числу vertex→fragment location-компонентов (критично для `gbuffers_*` и `d0_sky_map.vsh`).
5. **Ограничения `VulkanShaderPatcher.java`:**
   - Запрещены тернарные выражения, выбирающие сам сэмплер (`cond ? texA : texB` → исключение `conditional expressions cannot select opaque sampler values`). *(Аудит Photon: прямо сейчас таких мест **0**! `scene_history.glsl:359` выбирает результат вызова `catmull_rom_filter_fast_rgb(...) : textureLod(...)`, а `rtgi_temporal.csh` выбирает результат `texelFetch(...) : texelFetch(...)` — это безопасно.)*
   - Все `layout(local_size_*)` в compute обязаны быть литералами (в Photon уже везде литералы!).
   - Все `gl_VertexID` / `gl_InstanceID` Iris переписывает сам (`VulkanResourceTransformer.java:489-495`).
   - Глобальные неинициализированные переменные (как `light_color` в `gbuffers_all_translucent.fsh` из `AUDIT_AND_NEXT_PLAN.md` B2) Iris 26.4 инициализирует принудительно (`CompatibilityTransformer.initializeGlobals`), но лучше починить их явно.
   - **Осторожно с `MC_GL_EXT_*` в `StandardMacros.java`!** В Iris 26.4 на Vulkan определяются `MC_<ext>` для **всего** списка `VulkanShaderExtensions.EXTENSIONS` (150+ строк из `glslang`), **даже если конкретный GPU не включил это расширение**! В `VulkanShaderFeatures.java` реально включаются только `OPTIONAL_FEATURES` (FP16, Int16, Int8, 16/8-bit SSBO, SubgroupExtendedTypes) + опционально `KHR_compute_shader_derivatives` и `EXT_shader_subgroup_partitioned` через `supportedFeatures(device)`. Поэтому в шейдере нужно использовать **только гарантированно запрашиваемые Iris 26.4 расширения** и защищаться `#ifdef GL_EXT_...` (реальный макрос компилятора `shaderc`), а не только `MC_GL_...`!

---

## 2. Карта внедрения по всем файлам Photon (аудит кодовой базы)

### 2.1. Глобальный фундамент — `shaders/include/global.glsl`
Отличная новость: в `shaders/include/global.glsl:5–44` **уже заложена** (сейчас закомментирована) обвязка `HAS_F16` с алиасами `f16`, `f16vec2/3/4`, `f16mat*` → `float`/`vec*`!

Что нужно добавить/активировать в `global.glsl`:
1. **Единый блок расширений для Vulkan / SPIR-V 1.5 (и при желании OpenGL):**
   - `GL_EXT_shader_explicit_arithmetic_types_float16` (+ `GL_EXT_shader_16bit_storage`, `GL_EXT_shader_8bit_storage`) → `#define HAS_F16`, `#define HAS_STORAGE_16`, `#define HAS_STORAGE_8`.
   - `GL_KHR_shader_subgroup_basic`, `GL_KHR_shader_subgroup_vote`, `GL_KHR_shader_subgroup_ballot`, `GL_KHR_shader_subgroup_arithmetic`, `GL_KHR_shader_subgroup_shuffle`, `GL_KHR_shader_subgroup_quad` → `#define HAS_SUBGROUP`.
   - `GL_KHR_compute_shader_derivatives` (только для compute) → `#define HAS_CS_DERIVATIVES`.
   - `#define HAS_HW_CUSTOM_LINEAR` (под `#ifdef IRIS_VULKAN`, когда `image.*` и `.dat` `customTexture` имеют аппаратный `GlSampler.LINEAR`).
2. **Единые тонкие макросы-примитивы** (чтобы не плодить `#ifdef` в бизнес-логике):
   - `SG_ALL(cond)` / `SG_ANY(cond)` — под `HAS_SUBGROUP` раскрывается в `subgroupAll(cond)` / `subgroupAny(cond)`, без него — в `(cond)` (для conservative skip `if (SG_ALL(empty))` без `HAS_SUBGROUP` просто не пропускаем, т.е. `false`, а для `if (SG_ANY(work))` — `true`!).
   - `f16` / `f16vec2/3/4` — уже готовы в `global.glsl`! Добавить пару перегрузок `clamp01`, `max0`, `min1`, `sqr`, `max_of` для `f16vec*`.

---

### 2.2. Повсеместная карта улучшений по подсистемам Photon

#### A. Облака (`density.glsl`, `troposphere.glsl`, `cloud_scatter.csh`, `d1_clouds.csh`, `scatter_clipmap.glsl`)
1. **Аппаратный трилинейный/билинейный фетч (`HAS_HW_CUSTOM_LINEAR`):**
   - `troposphere.glsl:33-108` (`sample_fine_light_volume`): сейчас **24 `texelFetch`** (3× 8-tap ручной трилинейной фильтрации) потому что в Iris 1.8 `image.*` = `GL_NEAREST`. В Iris 26.4 `cloud_light_a_sampler` имеет `GlSampler.LINEAR`! Заменяется на **3 вызова `textureLod`** (с зажимом `z` внутри `[0.5..23.5] / 72.0` + смещения `24/72`, `48/72` чтобы не было подтекания между слоями `field`/`moment`/`sky_h`). Выигрыш: **-21 текстурный запрос на каждый кэш-лукап**, меньше кода и VGPR!
   - `cloud_scatter.csh:164-200` (`sample_coarse_img_trilinear`): аналогично **24 `texelFetch` → 3 `textureLod`** в pass 9!
   - `density.glsl:182-222` (`hzd_lut_r`, `hzd_lut_g`, `hzd_lut_b`): `cloud_profile_lut.dat.mcmeta` уже содержит `"blur": true, "clamp": true`! В Iris 26.4 `RawTexture` это уважает → **12 `texelFetch` → 3 `textureLod`** (или вообще 1 `textureLod`, когда `v_top == v_bot`) на каждом шаге первичного луча!
2. **Subgroup coherent empty-space skipping (`d1_clouds.csh` + `troposphere.glsl`):**
   - В `troposphere.glsl:722-727` (первичный марш) и `d1_clouds.csh:232` (convexity early-out): если `subgroupAll(empty)` — вся Wave32 пролетает пустой шаг синхронно без дивергенции; а если `subgroupAll(transmission <= 0.02)` — гарантированный ранний выход.
3. **Нативный FP16 в `d1_clouds.csh` / `troposphere.glsl` / `cloud_scatter.csh`:**
   - В `troposphere.glsl` (`128 VGPR / 4W / 17 SGPR spills`): хранение `close_pos_sum` (относительно `p0`), весов `ambient_rad`, `mie_p`, `sky_lobe`, `ground_air`, цветовых накопителей и локальных `vec4 A` в `f16vec3/4` способно опустить `VGPR 128 → <= 96` (**`MaxWaves 4 → 5–6`, +25–50% occupancy!**).
   - В `scatter_clipmap.glsl` (`bufferObject.5`, `coarse_saved[]` + `coarse_sky_h[]`): замена ручного `packHalf2x16`/`unpackHalf2x16` (`cloud_pack_fm`/`cloud_unpack_fm`) на нативный `f16vec4` SSBO (под `HAS_STORAGE_16`).

#### B. RTGI & ReSTIR (`rtgi_trace.csh`, `rtgi_restir_*.csh`, `rtgi_temporal.csh`, `rtgi_filter.csh`, `rtgi_emitter_index.csh`, `rtgi_world_cache.glsl`)
Это **главные потребители GPU-времени и регистров** в Photon (по `AUDIT_AND_NEXT_PLAN.md`):
1. **`deferred1_a` (`rtgi_trace.csh` + `path_trace.glsl`) — `256 VGPR / 2W / 2048 B Scratch / 99 VGPR spills` (единственный проход с VGPR-спиллами!):**
   - Перевод радиации, albedo, нормалей, throughput, emissive,sky/direct цветов в `f16vec3` внутри `evaluate_path_trace()` — **главный кандидат на полную ликвидацию 2048 B VGPR-спиллов** и скачок `MaxWaves 2 → 4`!
   - `bufferObject.1` (`rtgi_world_cache.glsl`) и `bufferObject.0/3` (`ReSTIR GI/DI`): замена ручного `packHalf2x16`/`unpackHalf2x16` на нативные `f16vec4` / `uint16_t` структуры (`HAS_STORAGE_16`).
2. **`deferred1_d` & `deferred1_e` (`rtgi_restir_spatial.csh`) — `160 VGPR / 3W / 33 SGPR spills` (`1.16 ms`, #2 проход в кадре):**
   - Перевод локальных резервуаров (radiance, normal, target pdf) в `f16vec3/f16` → пробитие порога `160 → 128 VGPR` (`MaxWaves 3 → 4`, +33% occupancy).
   - `subgroupShuffle` для бесплатного шаринга резервуаров между соседними пикселями в `8×4` тайле без доп. чтений SSBO!
3. **`deferred2_a` (`rtgi_temporal.csh`) — замена `shared` LDS `4×8` на `subgroupShuffle`:**
   - Сейчас `rtgi_temporal.csh:58-60` использует `shared vec4 s_dual[4][8]`, `shared vec4 s_pos_n[4][8]`, `shared uint s_meta[4][8]` + `barrier()` ради 3×3 окна внутри **ровно одного `8×4` Wave32 тайла** (32 потока)!
   - На GPU с `gl_SubgroupSize == 32` (AMD RDNA2/3/4 Wave32, NVIDIA Warp32) весь 3×3 обмен делается через `subgroupShuffle(val, ny * 8 + nx)` — **ноль LDS, ноль `barrier()`**! *(Нужна проверка `gl_SubgroupSize == 32` или fallback на `shared` для Wave64/Xe16.)*
4. **`deferred_a/b/c/d` (`rtgi_emitter_index.csh`) — замена `shared membership[512]` + `word_counts[16]` на `subgroupBallot` + `subgroupAdd`:**
   - Сейчас 64 потока пишут `membership[z * 64 + lane] = uint(member)` в LDS, делают `barrier()`, потом 16 потоков крутят цикл на 32 бита, чтобы собрать битовую маску (`rtgi_emitter_index.csh:100-130`).
   - С `subgroupBallot(member)` битовая маска **32 вокселей собирается за 1 инструкцию на GPU** вместо 32 чтений LDS! А `word_counts` суммируется через `subgroupAdd(bitCount(mask))`!

#### C. PT-тени (`shadow_trace_temporal.csh`, `shadow_filter.csh`, `shadow_denoise.glsl`)
1. `shadow_trace_temporal.csh:86-87`: сейчас `shared vec4 tile_raw[4][8]` + `shared vec2 tile_aux[4][8]` + `barrier()` для 3×3 тайла `8×4`. Точно так же переводится на `subgroupShuffle` (когда `gl_SubgroupSize == 32`) + `f16vec4` для `tile_raw`.
2. `shadow_denoise.glsl` (`bufferObject.2`): замена `packHalf2x16`/`unpackHalf2x16` на нативный `f16vec4` (или `u16vec2`).
3. `shadow_filter.csh`: `f16vec3` для фильтруемых теней/SSS → рост occupancy.

#### D. PT-отражения (`pt_refl_trace.csh`, `pt_refl_temporal.csh`, `pt_refl_filter.csh`, `pt_refl_storage.glsl`)
1. `pt_refl_temporal.csh:35`: `shared uint wg_has_rough` + `atomicOr` + `barrier()` заменяется на **1 инструкцию `subgroupAny(is_rough)`** (для `8×4` тайла при `gl_SubgroupSize == 32`), без LDS-атомиков и барьеров!
2. `pt_refl_storage.glsl` (`bufferObject.8`): сейчас 48 байт/пиксель с ручным `packHalf2x16` → нативные `f16vec4` поля.
3. `pt_refl_trace.csh`: `f16vec3` для трассируемой радиации и материала → снижение VGPR (`160 → 128`).

#### E. 3D Froxel Volumetric Fog (`froxel_inject.csh`, `froxel_integrate.csh`, `froxel_fog.glsl`)
1. `froxel_fog.glsl` (`bufferObject.6`): сейчас хранит `6×FP16` (scattering + transmittance) через `uvec3` + `packHalf2x16`/`unpackHalf2x16` → нативный `f16vec4` / `f16vec2` (или `f16vec3` packed).
2. `froxel_inject.csh`: `subgroupAll(empty_froxel)` для быстрого пропуска пустых 4×4×2 кирпичей, `f16vec3` для локальных эмиттеров и накопления рассеяния (`96 → 64–80 VGPR`).

#### F. Пост-обработка и фуллскрин-проходы (`d4_deferred_shading.fsh`, `c1_blend_layers.fsh`, `c4_taa_exposure.fsh`, Bloom `composite5..18`)
1. `d4_deferred_shading.fsh` (`96 VGPR / 5W`): перевод цветовых/материальных промежуточных `vec3` в `f16vec3` + проверка `MAX_COLOR_BUFFERS` (если когда-либо понадобятся доп. буферы).
2. `T7` Compute Bloom (SPD / Dual Kawase): с `subgroupQuadSwap*` / `subgroupShuffle` даунсэмпл 4–5 мипов делается за **1 compute dispatch** (AMD Single Pass Downsampler) вместо 14 FBO-проходов `composite5..18`!
3. **Аудит `VulkanShaderInterface`:** прогнать все `gbuffers_*.vsh/fsh` и `d0_sky_map.vsh/fsh` через `glslangValidator -V --target-env vulkan1.2` и проверить лимит varying-компонентов (особенно `gbuffers_all_translucent`, `gbuffers_all_solid`, `d0_sky_map`).

#### G. Мгновенные настройки без перезагрузки — `shaders/realtime.properties`
По нашему скрипту анализа `shaders/settings.glsl`:
- Всего числовых `#define` со слайдерами: **160**.
- **141 опция** — **чисто runtime** (нигде не участвуют в `#if`/`#ifdef`), например:
  - Облака и погода: `RAIN_OPACITY`, `SNOW_OPACITY`, `WEATHER_*_BIAS`, `WEATHER_*_VARIATION_SPEED`, `CLOUD_SHADOWS_INTENSITY`, `CLOUDS_VOLUMETRIC_DETAIL_STRENGTH`, `CLOUDS_VOLUMETRIC_WIND_SPEED`, `CLOUDS_FRACTUS_STRENGTH`, `CLOUDS_VOLUMETRIC_DISTANCE` и др.
  - Освещение и PT: `RTGI_INTENSITY`, `RTGI_FILTER_PHI`, `RTGI_SPP_CAP`, `RTGI_MIN_ACCUM`, `RTGI_ADAPT_STRENGTH`, `RTGI_MAX_RADIANCE`, `SUN_INDIRECT_BOOST`, `SUN_I`, `MOON_*`, `SKYLIGHT_I`, `CAVE_LIGHTING_I`, `NETHER_*`, `END_*`, `SSS_INTENSITY`, `SHADOW_PENUMBRA_SCALE`.
  - Пост-обработка и атмосфера: `EXPOSURE_*`, `GRADE_*`, `BLOOM_*`, `ATMOSPHERE_*`, `AURORA_BRIGHTNESS`, `WEATHER_FOG_INTENSITY`, `WATER_*` и т.д.
- **8 опций** (`RTGI_RESOLUTION`, `CLOUDS_TEMPORAL_UPSCALING`, `REFRACTION`, `GRADE_WHITE_BALANCE`, `DEBUG_VIEW`, `GI_DEBUG`, `AURORA_NORMAL`, `AURORA_SNOW`) используются в числовых `#if` — Iris 26.4 поддерживает их в `realtime.properties` автоматически (не перезагружает пак, пока не меняется ветка `#if`).
- **11 опций** (`PT_BOUNCES`, `RT_CLIPMAP_SIZE`, `CLOUDS_PT_BOUNCES`, `FROXEL_QUALITY`, `RT_AO_*`, `TEXTURE_FORMAT`, `AUTO_EXPOSURE`, `INFO`, `RTGI_VOXELIZE_ENTITIES`) — структурные, остаются обычными `#define`.
- **Уникальный плюс `realtime.properties`:** это **один отдельный файл ~130 строк** (`NAME = float` / `NAME = int`). В `shaders/*.glsl` **не нужно менять ни одной строчки кода**! Iris 26.4 сам заменяет их на `settingsUniform_<NAME>` в UBO, а Iris 1.8 просто игнорирует этот файл! *(Осторожно только с опциями, которые стоят внутри `const` выражений или в `shaders.properties` — Iris 26.4 сам проверит их при загрузке и напишет warning, если какая-то опция не может быть realtime.)*

#### H. Валидация в `tools/shadercheck/`
Добавить в `tools/shadercheck/check.py` флаг `--vulkan` (прогон `glslangValidator -V --target-env vulkan1.2 --auto-map-bindings --auto-map-locations`), чтобы ловить любые SPIR-V несовместимости офлайн без запуска Minecraft 26.4.

---

## 3. Два архитектурных варианта: совместимость vs «только Iris 26.4+»

Главный страх пользователя абсолютно обоснован: если наивно писать `#ifdef IRIS_VULKAN ... #else ... #endif` в каждом шейдере, код быстро превратится в нечитаемую кашу с расходящимися багами между GL и Vulkan. Но на практике **блоат зависит не от факта поддержки двух версий, а от того, КАКИЕ именно фичи мы заводим через `#ifdef`**.

Ниже — честное сравнение обоих вариантов с оценкой реального объёма усложнений.

---

### Вариант A: Двойная совместимость (Iris 1.8+ OpenGL **и** Iris 26.4+ GL/Vulkan) — «Умная абстракция без блоата»

**Как устроено, чтобы НЕ было блоата:**
Мы **НЕ дублируем алгоритмы**! Вместо этого делим все фичи 26.4 на 3 уровня:
1. **Нулевой блоат в GLSL (0 `#ifdef`):**
   - `shaders/realtime.properties` — 1 файл на ~120 слайдеров. На 26.4 — мгновенные настройки; на 1.8 — молча игнорируется.
   - Vulkan-чистый GLSL (`check.py --vulkan`, явная инициализация глобалов, отсутствие тернарных сэмплеров, литеральные `local_size`) — делает код чище **для всех** версий.
2. **Макро-абстракция в `global.glsl` (1 место, ~40 строк):**
   - `f16` / `f16vec2/3/4` — **уже есть** в `global.glsl`! На Iris 26.4 Vulkan это реальный `float16_t`/`f16vec*`, на Iris 1.8 GL — `float`/`vec*`. В самих шейдерах пишется просто `f16vec3 rad = ...;` — **ноль `#ifdef` в рабочих проходах!** *(Единственное требование — аккуратные конструкторы `f16(x)` там, где `shaderc` строг к implicit downcast `float → float16_t`.)*
   - `SG_ALL_EMPTY(cond)` / `SG_ANY_WORK(cond)` — 6 строк в `global.glsl`, в шейдерах 1 строка без `#ifdef`.
3. **Точечные локальные ветки (всего 4–5 изолированных хелперов во всём паке!):**
   - `hzd_lut_{r,g,b}` в `density.glsl` (15 строк: `#ifdef HAS_HW_CUSTOM_LINEAR` → `textureLod`, `#else` → 4-tap `texelFetch`).
   - `sample_fine_light_volume` в `troposphere.glsl` и `sample_coarse_img_trilinear` в `cloud_scatter.csh` (2 хелпера: 3 `textureLod` vs 24 `texelFetch`).
   - `rtgi_emitter_index.csh` (15 строк: `subgroupBallot` vs `shared membership`).
   - `pt_refl_temporal.csh` (5 строк: `subgroupAny` vs `shared wg_has_rough`).
   - **Что осознанно НЕ трогаем в Варианте A:** НЕ переписываем layout SSBO (`bufferObject.0..8`) на два несовместимых формата (`f16vec4` vs `uint packHalf2x16`), т.к. это действительно дало бы двойную поддержку структур памяти и высокий риск рассинхрона. Оставляем `packHalf2x16`/`unpackHalf2x16` в SSBO (он быстрый — 1 инструкция `v_cvt_pkrtz_f16_f32` на RDNA2!), а `f16vec*` используем в **регистрах и ALU** (где и сидят VGPR-спиллы!).

#### Pros (Вариант A)
- **Стабильная база остаётся рабочей:** Minecraft 1.21.x + Iris 1.8+ (где сейчас работают моды, Distant Horizons, Voxy, Viewfinder MCP и твой отлаженный пайплайн замеров) продолжает работать на 100%.
- **Реальный блоат минимален:** ~60–90 строк `#ifdef` **на весь шейдерпак** (45+ тысяч строк), сосредоточенных в `global.glsl` и 4–5 коротких функциях-хелперах.
- **Получаем ~80–85% всего профита Iris 26.4:**
  - `realtime.properties` (100% профита),
  - FP16 в регистрах/ALU (`deferred1_a` VGPR spills, `deferred1_d/e`, `deferred2_c` — ~90% профита FP16),
  - Аппаратная трилинейная/билинейная фильтрация облачного кэша и LUT (100% профита),
  - Subgroup ballot/any/empty-skip (~80% профита subgroups),
  - 100% готовность к Vulkan/SPIR-V (0 багов при переходе на MC 26.4).
- **Единый офлайн-бенчмарк:** `tools/offline` (OpenGL/ModernGL) продолжает работать без переписывания на Vulkan!

#### Cons (Вариант A)
- **Нельзя использовать нативный 8/16-bit layout в SSBO** без дублирования объявлений `buffer` (теряем ~10–15% экономии пропускной способности памяти SSBO по сравнению с нативным `uint8_t`/`f16vec4`, хотя `packHalf2x16` уже даёт 16-bit хранение в `uint`).
- **Нельзя отказаться от `shared`-фоллбеков** в `rtgi_temporal.csh` / `shadow_trace_temporal.csh` / `rtgi_emitter_index.csh` (хотя даже на чистом Vulkan нужен fallback для Intel Xe `subgroupSize=16` и AMD `Wave64`, так что `shared` всё равно почти наверняка придётся держать!).
- **Нельзя полагаться на `MAX_COLOR_BUFFERS > 16`** и `VK_KHR_compute_shader_derivatives` без фоллбека.
- **Тестировать нужно две цели:** OpenGL (`check.py`) и Vulkan (`check.py --vulkan` + в перспективе live MC 26.4).

---

### Вариант B: Только Iris 26.4+ (два подварианта: `B1: 26.4+ GL+Vulkan` и `B2: 26.4+ Vulkan-only`)

**Как устроено:**
Официально поднимаем минимальное требование пака до **Iris 26.4+** (MC 26.4+).
- В **B1 (26.4+ GL+Vulkan):** можем безусловно рассчитывать на `realtime.properties`, но в GLSL всё ещё нужна совместимость с OpenGL-бэкендом Iris 26.4 (т.е. без обязательного `shaderFloat16`/subgroups). По факту это почти Вариант A, только мы отсекаем пользователей 1.21.x!
- В **B2 (26.4+ Vulkan-only, `#ifndef IRIS_VULKAN #error`):**
  - Безусловно включаем `#version 450 core`, `GL_EXT_shader_explicit_arithmetic_types_float16`, `GL_EXT_shader_16bit_storage`, `GL_EXT_shader_8bit_storage`, `GL_KHR_shader_subgroup_*`.
  - Полностью **выкидываем** из кода:
    - 4-tap ручной bilinear `hzd_lut_{r,g,b}` в `density.glsl` (-55 строк),
    - 24-tap ручной trilinear `sample_fine_light_volume` и `sample_coarse_img_trilinear` (-110 строк),
    - 85 вызовов `packHalf2x16`/`unpackHalf2x16` в 12 файлах (прямые `f16vec4` / `uint16_t` / `uint8_t` поля в `bufferObject.0..8`),
    - `shared membership[512]` в `rtgi_emitter_index.csh`, `shared wg_has_rough` в `pt_refl_temporal.csh`,
    - старые GL-костыли в `global.glsl` (`MC_VERSION < 11700`, `MC_GL_VENDOR_INTEL attribute`, `#extension GL_ARB_shader_image_load_store` в 50 `.vsh` файлах).
  - Везде напрямую пишем чистый современный Vulkan GLSL 450 без единого `#ifdef IRIS_VULKAN`.

#### Pros (Вариант B2 — Vulkan-only)
- **Нулевой блоат совместимости:** один чистый кодовый путь, минус ~350–500 строк старых GL/Iris-1.8 обходов.
- **Максимальное использование железа:** прямые 8/16-bit SSBO (проще и компактнее `voxel_face_cache`, `pt_refl_storage`, `froxel_fog`, `rtgi_world_cache`, `ReSTIR`), нативные `f16vec*` без макро-обёрток, нативные subgroup-примитивы, аппаратный `textureLod` для `image.*` и `.dat`.
- **Чистый фокус на будущее:** когда Iris 26.4+ поднимет лимит `image.* > 16` или добавит новые Vulkan-фичи (например, `VK_KHR_ray_query` в будущих версиях 26.5+/27.x), не придётся тащить за собой GL-якорь.

#### Cons (Вариант B2 — Vulkan-only)
- **Полная потеря стабильной рабочей среды прямо сейчас:**
  - Ломается **твой текущий рабочий клиент Iris 1.8+** (MC 1.21.x), включая **Viewfinder MCP** (инструмент живого профилирования и `find_nan_source`), пока Viewfinder и экосистема модов (DH, Voxy, Sodium) не стабилизируются на MC 26.4 Vulkan.
  - Ломается **весь локальный офлайн-бенчмарк** (`tools/offline/` + `tools/cloud_eval/bench.py` работают на OpenGL через `moderngl`!). Чтобы тестировать облака, придётся либо портировать весь офлайн-харнесс на Vulkan (`wgpu`/`vulkan-python`), либо держать OpenGL-совместимость.
- **Даже на Vulkan-only не все расширения гарантированы на 100% GPU:**
  - `VulkanShaderFeatures.java` запрашивает `shaderFloat16` / `storageBuffer8BitAccess` / `computeDerivativeGroupQuads` как **`OPTIONAL_FEATURES`** (не `REQUIRED_FEATURESET`)! На старых GTX 10-серии (Pascal не имеет быстрого/нативного FP16), старых AMD Polaris/Vega и особенно **macOS / MoltenVK** часть опциональных фич может быть выключена.
  - `gl_SubgroupSize` на разных GPU разный (NVIDIA = 32, AMD = 32 или 64, Intel Arc = 8/16/32) — значит для `8×4` тайлов `subgroupShuffle` всё равно потребует `gl_SubgroupSize == 32` проверки или `shared`-пути.
- **Iris 26.4 ещё активно пилится** (судя по коммитам декабря 2026: `26.4.1 support`, `Multiple fixes for 26.4 + AMD workaround`, `Add VK protection`, `Minor fixes to Vulkan bind issues`). Привязываться намертво к бранчу, который меняется каждую неделю — высокий риск постоянно чинить чужие регрессии вместо развития Photon.

---

## 4. Сводная таблица сравнения и рекомендация

| Критерий | Вариант A (Iris 1.8+ и 26.4+) | Вариант B1 (26.4+ GL+Vulkan) | Вариант B2 (26.4+ Vulkan-only) |
|---|---|---|---|
| Работает на текущем стабильном Iris 1.8+ | **Да** | Нет | Нет |
| Работает `tools/offline` & `bench.py` (ModernGL) | **Да** | Да (если без VK-only) | **Нет** (нужно переписывать на Vulkan) |
| Работает `realtime.properties` в 26.4 | **Да (100%)** | Да (100%) | Да (100%) |
| FP16 в регистрах/ALU (`MaxWaves` + фикс spills) | **Да (~90% выигрыша)** | Да | Да (100%) |
| Аппаратный linear на `image.*` и `.dat` в 26.4 | **Да (100%)** | Да | Да (100%) |
| Нативные 8/16-bit SSBO без `packHalf2x16` | Нет (остаётся `packHalf2x16`) | Нет | **Да** |
| Объём `#ifdef`-блоата в коде | **Низкий (~60–90 строк в 5 файлах)** | Низкий | Минимальный (но всё равно нужны guard'ы на `OPTIONAL_FEATURES` и `SubgroupSize`) |
| Риск поломки на нестабильном Iris 26.4 / GTX / macOS | **Минимальный** | Средний | **Высокий** |

### Рекомендуемая стратегия: **Вариант A сейчас → эволюция в B2, когда 26.4+ станет основным стабильным релизом**

Почему **Вариант A** сейчас объективно лучше:
1. По факту ты получаешь **~85% всех реальных плюсов Iris 26.4** (`realtime.properties`, FP16 ALU/VGPR, аппаратный `textureLod` для `cloud_light_a` и `cloud_profile_lut`, `subgroupBallot`/`subgroupAny`/`subgroupAll`, 100% SPIR-V-чистоту), добавив **меньше 100 строк `#ifdef`** во всём проекте.
2. Ты **не ломаешь** свой стабильный Iris 1.8+, Viewfinder MCP и GPU-бенчмарк `tools/cloud_eval/bench.py`.
3. Когда MC 26.4 + Iris Vulkan + Sodium + Viewfinder станут основным стабильным стеком (и если понадобится прямой 8/16-bit SSBO или появятся новые Vulkan-фичи вроде >16 storage images / ray query), переход с Варианта A на Вариант B2 сведётся к простому удалению `#else`-веток из 5 файлов!

---

## 5. Пошаговый план внедрения (для выбранного варианта)

### Этап 0 — Завод Photon в Iris 26.4 + Sodium Vulkan — **ВЫПОЛНЕНО (`8fae7d9`, `f80b08f`)**
- [x] Изолированы и устранены оба главных Vulkan/RADV-боттлнека: `const`-массивы в `OpVariable Function` (`-2.91 ms`) и циклические `OpUndef OpPhi` от `spirv-opt --ssa-rewrite` (`-1.02 ms`).
- [x] Отключена запись нечитаемых occupancy-битов `8..17` на `INFO < 4`, исправлен B1 в `pt_refl_trace.csh`, добавлены ранний radius-check и скип перезаписи gbuffer-слотов в `voxel_face_cache.glsl`.
- [x] Проверена чистота кадра: `0` ошибок Iris по 211 программам, `0` NaN/Inf по 24 текстурам, `0` Scratch и `0` VGPR-спиллов; `99 FPS` (GL) → **`127 FPS` (Vulkan)**.
- [x] Добавлен флаг `--vulkan` в `tools/shadercheck/check.py` (офлайн-компиляция в реальный Vulkan 1.2 / SPIR-V 1.5 с `IRIS_VULKAN`, `HAS_F16`, `HAS_SUBGROUP`), переименованы зарезервированные в Vulkan параметры `sampler` в `bicubic.glsl` и `final.fsh`.

### Этап 1 — «Бесплатные» фичи 26.4 и фундамент в `global.glsl` — **ВЫПОЛНЕНО (`fff032b`, `4fb965d`)**
- [x] Создан `shaders/realtime.properties` (57 безопасных мгновенных слайдеров без регрессии `deferred2_c`).
- [x] В `shaders/include/global.glsl` активированы `HAS_HW_CUSTOM_LINEAR`, `HAS_F16`, `HAS_SUBGROUP`.

### Этап 2 — Точечные 26.4 ускорения — **ВЫПОЛНЕНО (`fff032b`)**
- [x] **Облака (`HAS_HW_CUSTOM_LINEAR`):** `textureLod` для `cloud_profile_lut` (`density.glsl`) и `cloud_light_a_sampler` (`troposphere.glsl`, `cloud_scatter.csh`).
- [x] **Subgroup quick wins (`HAS_SUBGROUP`):** `subgroupBallot` в `rtgi_emitter_index.csh` и `subgroupAny` в `pt_refl_temporal.csh` (`0.056 → 0.040 ms`).

### Этап 3 — Углубление FP16, Single-Exit DDA, Safe-Zone Shadow Culling и аудит фрагментов — **ВЫПОЛНЕНО (`2026-12-27`)**
- [x] Базовый FP16 в `troposphere.glsl` (`deferred2_c`: `144 → 128 VGPR / 8W`, `1.52 → 1.41 ms`) и `path_trace.glsl`.
- [x] Single-exit `voxel_dda.glsl` + `f16vec3` loop-state + FP16 `PathTraceSample` + return-by-value `rtgi_restir_gi.glsl`: **`deferred1_a` `192 → 160 VGPR / 6W / UPhi 10→2` (`0.857 → 0.738 ms`)**, **`deferred4_a` `128 → 112 VGPR / 9W` (`0.066 → 0.061 ms`)**, `deferred1_e` `PreV 121→114` (`0.608 → 0.596 ms`). *(Попытка паковать скаляры `troposphere.glsl` в `f16vec4` дала `128→144 VGPR` / `+0.114 ms` — откатана.)*
- [x] **`Shadow Terrain solid` (`-34.5%`):** `shadow.culling = reversed` (`SafeZoneCullingFrustum`) + динамический `voxelDistance = RT_CLIPMAP_SIZE * 0.5` + 4-кадровая амортизация `voxel_face_cache_deposit` в `shadow.vsh` + очистка анимаций в `PROGRAM_SHADOW_SOLID` → **`1.972 → 1.291 ms` (`-0.681 ms`)**, общий кадр **`9.906 → 9.017 ms` (`101.0 → 110.9 FPS`)** при `0` ошибок и `0` NaN/Inf.
- [x] Расширен `tools/vulkan/radv_stats.c` (`--gfx`) для графических фрагментных проходов RADV ACO: все fullscreen-проходы (`deferred4`, `deferred3`, `deferred2`, `composite1`, `composite4`, `composite19`, `final`) имеют `0 Scratch / 0 SpV / 0 FArr`; `deferred3` (AO) ≈ `0.08–0.15 ms`, `ENVIRONMENT_REFLECTIONS` (SSR) ≈ `0.00 ms` под `PT_REFLECTIONS`.

### Этап 4 — (Только если позже решим перейти на Вариант B2 / Vulkan-only)
1. Перевод `bufferObject.0..8` на нативные `f16vec4`/`uint16_t`/`uint8_t` (удаление `packHalf2x16`/`unpackHalf2x16`).
2. Удаление `#else`-веток совместимости с Iris 1.8 и старых GL-костылей.
*(Compute Bloom / T7 снят с приоритета: на Vulkan все 14 FBO-проходов Bloom стоят `0.05–0.06 ms`.)*
