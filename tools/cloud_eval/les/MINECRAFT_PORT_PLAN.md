# Handoff & План развития объёмных облаков Photon (актуально на 25.12.2026)

> **Старт для нового агента:** Прочитай этот документ целиком + `.agents/skills/photon-pt/SKILL.md`, затем проверь `git status --short` и `git log -3 --oneline`.
> **Текущее состояние дерева:** ветка `copy-arena`, Этапы 2.2–2.6 (фикс транзишнов/wetness, плотный дождь, двухзонный `sun_depth`, оптимизации `d0`/`cloud_scatter`/`d1_clouds`, переделка редких `Cb incus` наковален + CLI-стенд `tools/cloud_eval/bench.py`) приняты пользователем и готовы к коммиту.
> **Утверждённый масштаб/высота:** пользователь утвердил реалистичные `CLOUDS_SCALE = 1.0` и `CLOUDS_VOLUMETRIC_ALTITUDE = 1500.0` (оставляем их).

---

## 1. Жёсткие правила пользователя (соблюдать БЕЗ ИСКЛЮЧЕНИЙ)

1. **СКРИНЫ НЕ АНАЛИЗИРОВАТЬ САМОМУ И НЕ ПРОВЕРЯТЬ ЦИФРЫ ПО СКРИНАМ!** При пулле любых скриншотов (из `viewfinder` или офлайн-рендеров) **НЕ открывать их `read_file`, НЕ оценивать визуал словами, НЕ снимать метрики с PNG-скринов** — просто сохранить в `tools/cloud_eval/les/scratch/` + оформить артефакт и отдать напрямую пользователю на просмотр.
   - Для собственной диагностики используй **только** `check.py`, `Suite.verify()`, 3D-аудит геометрии/плотности (`sample_geometry_grid`), `find_nan_source`, аппаратные GPU-замеры (`GL_TIME_ELAPSED` / `profile_frames` + TDP от `230W` макс через `/sys/class/drm/card1/device/hwmon/hwmon4/power1_average`), `AMD_DEBUG=cs,stats` (VGPRs / Max Waves / Spills) и линейные HDR-буферы PT vs RT.
   - **Не гоняй PT на каждом чихе** — для визуальных A/B-правок достаточно быстрого RT vs RT, а PT оставлять только на крупные световые проверки или финальный чек.
2. **Старый `shaders/include/sky/clouds/troposphere.glsl` НЕ читать** (не лезть в `git show` до Фазы 1).
3. **Поверхность, края и принятую физику UCLA-LES из `b22b8fe` (v3) НЕ ЛОМАТЬ!**
   - **Сохраняем нетронутыми:**
     - Двухкаскадный физический солвер `cloud_scatter.csh` + `scatter_clipmap.glsl` (`96×96×24` fine `8×8 км` + `64×64×16` coarse `48×48 км` в `bufferObject.5` SSBO + направленный двухпотоковый горизонт `>23 км`) и транспорт в `troposphere.glsl`.
     - Официальный 128³ шум `shaders/image/cloud_shape.dat` (`colortex6`, `NubisVoxelCloudNoise`: `R/G` Curly-Alligator, `B/A` Alligator) — `GP7/b22b8fe` `ValueErosion` поверхности и `F1 Fractus`.
     - **UCLA-LES адиабатическую кривую плотности** (`lwc = d * (0.38 + 0.62 * d) * adiabatic`, `extinction ≈ 0.115` — **НИКАКОГО** `pow(d, 0.45)`, **НИКАКИХ** искусственных затемнителей вроде `stormDark`!).
     - Базовая 3D-текстура формы `shaders/image/cloud_detail.dat` (`colortex7`, `128³ RGBA8`, `2×2×2` SS): Guerrilla HZD Perlin-Worley (`R`) + 3 октавы Worley fBm (`G/B/A`).
     - Таблицы профилей `Nubis Evolved` в `shaders/image/cloud_profile_lut.dat` (`customTexture.cloud_profile_lut`, `64×64 RGBA8`, `16 КБ`, `0` новых слотов `image.*`, ручной 4-tap bilinear в `density.glsl`).
4. **Только Iris** (`CUSTOM_IMAGES`, `COMPUTE_SHADERS`, `SSBO`). Лимит `image.*` — **строго ≤ 16** (сейчас `14/16` в норме, `15/16` с `GI_DEBUG`).
5. **Целевой бюджет GPU:** **≤ 4.0 мс макс** на RX 6800 XT суммарно на всю облачную подсистему (TDP макс = **`230W`**; всегда выводить TDP рядом с мс, чтобы отличать register/latency stalls от реальной загрузки ALU/TEX!).
6. **Границы правок:**
   - **НЕ трогать:** игровую автоэкспозицию, баланс белого, тонмаппер; верхние слои (`altocumulus.glsl`, `cirrus.glsl`, `noctilucent.glsl`) — оставлять совместимыми.
   - **Временный `#define CLOUDS_PHASE1_LES`** и `shaders/image/tmp_les_1440.dat` (`customTexture.les_water_tex`) удалить только на финальном Шаге 4.
   - **Не трогать** `.gitignore` и `docs/research/cloud_refs/`. Новые коммиты делать только после приёмки / по запросу пользователя.
   - **Работать строго по 1 этапу за раз** с приёмкой пользователя.

---

## 2. Что уже сделано, принято пользователем и проверено

### 2.1. Этап 1 (Шаг 3.2 — ПРИНЯТ ПОЛЬЗОВАТЕЛЕМ, закоммичен в `52f58be` + `eb2c10f`)
- **Удалён `H5 Horizon Ring`** (`18–48 км`), чтобы на горизонте не рисовались принудительные ~30% комки.
- **Мезомасштабные пространственные погодные ячейки (`~24 км`, радиус `~10–14 км`)** в [coverage_map.glsl](../../../shaders/include/sky/clouds/coverage_map.glsl) и [density.glsl](../../../shaders/include/sky/clouds/density.glsl):
  - Повёрнутая на 33° сетка с C2 Perlin warp, согласованно управляющая 2D-картой и 3D-высотами (`max_h`, `h_from_cov`, `table_cu`).
  - **Критическое правило (не ломать!):** каждый архетип считается в **строго константном масштабе**, а смешиваются только готовые выходы `coverage`/`top_type` (никогда не делить мировую координату `adv` на пространственно меняющийся масштаб/растяжение — иначе на больших `world_xz`/`world_age` возникает фазовый срыв с рваными зубцами!).
  - В обычные сухие дни с одной точки видны разные режимы по сторонам горизонта + **~22% чистых окон без нижних облаков**; в дождь/грозу — сплошной фронт (`spatial_mix = 0`).
- **Ясные и верхнеярусные режимы (0% нижних комков)** в [profiles.glsl](../../../shaders/include/weather/profiles.glsl) и [clouds.glsl](../../../shaders/include/weather/clouds.glsl):
  - `Day 11` (`profile_clear`, ~12% сухих дней): `0%` нижних облаков + еле заметный `cirrus (~5%)`.
  - `Day 19` (`profile_upper_only`, ~15% сухих дней): `0%` нижних + выраженные `cirrus`, `cirrocumulus` и `altocumulus`.
- **Кастомные типы без `cos()`-рельс** (в ячейках, ротации дней и на якорях, упакованы в `organization.w.zw`):
  - `Day 17` (`A3` Cloud Streets): непериодический анизотропный Perlin fBm (`3.8:1` вдоль ветра) + кучевые ячейки (`across/along = 2.37`).
  - `Day 18` (`B2/B3` Stratocumulus undulatus): непериодические поперечные волновые валы (`across/along = 0.60`).
  - `Day 20`: якорь мульти-зонного неба (`360°` панорама с разными режимами и чистыми окнами).
  - Полный список тестовых якорей `Day 10..20` (на Шаге 4 спрятать за `#define CLOUDS_DEBUG_DAY_ANCHORS`).
- **Фикс дальних теней, грозы и `Fractus` под штормом (`eb2c10f`):**
  - Грубый 3D-каскад `CLOUD_COARSE_EXTENT` расширен с `28 км` до **`48 км`** (`±23 км` реального 3D-рассеяния, `0` доп. стоимости GPU).
  - `cloud_horizon_incident_fallback` переведён на реальную локальную высоту внутри облака `local_h` (`cloud_view_density_h`) + консервативный вертикальный канал диффузии сверху вниз (`D10/D13/D20` `p50 = 1.00`, `RelY = 7–10%` против 128 SPP PT!).
  - В `cloud_scatter.csh` добавлено энергосохраняющее замыкание диффузии при завершении `MARCH_STEPS` / горизонтальной границе клипмапа (`D16_STORM` `p50: 0.79 → 0.96`).
  - В `density.glsl` + `troposphere.glsl`: клочья `hzd_fractus_density` (сигнал `local_h < 0`) наследуют `sun_tau` и свет напрямую от базы основного облака `+180 м` выше в **обоих каскадах** (`fine` + `coarse`).

### 2.2. Этап 2.1 (checkpoint-коммит `f18d971` — ЗАКОММИЧЕН)
- Убран 10-кратный статический инлайнинг `clouds_world_weather_field`, `cf_perlin2` переведён на безветвящийся bit-hash `cf_grad_dot`, `sample_cloud_ndf`/`clouds_storm_mask`/`fractus jit` переведены на 1-tap `noisetex.rga`, починен консервативный `cloud_column_is_empty` (`cov <= 0.085` и `hzd_lut_hmax`), дедуплицированы LUT-выборки и добавлен ранний выход на ясные дни (`0.23 мс`).

### 2.3. Этап 2.2–2.5 (НЕЗАКОММИЧЕННЫЕ правки поверх `f18d971` — на визуальной и игровой приёмке пользователя!)
Уже внедрено, перезагружено в живой Minecraft и проверено (`check.py = 0`, `Suite.verify = 0 drift`, 3D-аудит `max_clip = 0.00%`, живой MC `find_nan_source` = `0 NaN/Inf` по 25 текстурам):
1. **Починен дёрганый транзишн погоды и «таймлапс» при замороженных тиках:**
   - В `coverage_map.glsl` полностью убрано деление `adv` на меняющиеся во времени `base_stretch`/`base_scale` (только константные масштабы архетипов + смешивание выходов).
   - В `clouds.glsl`, `core.glsl` и `d0_sky_map.fsh` облака отвязаны от real-time `wetness` (`wetnessHalfLife` дрейфовал минутами даже на паузе тиков) — теперь облака зависят только от `rainStrength` и `thunderStrength` (`0.0` дрейфа при `wetness: 0→0.85` на `world_age = 500k`, `weather_wind()` 0-arg overload сохранён для `displacement.glsl`).
2. **Новый сплошной плотный дождь + старый просветный дождь как сухой профиль:**
   - Старый тонкий просветный профиль сохранён в `profiles.glsl` как `profile_broken_overcast` и добавлен в ротацию сухих дней (`clouds.glsl`).
   - `profile_overcast` + дождевой floor в `coverage_map.glsl` переделаны в плотный сплошной Nimbostratus (`max_height = 0.70`, `type_bias = -0.35`, покрытие в дожде `[0.78..0.98]` без голубых дыр).
3. **Починены случайные тёмные пятна на средних/дальних кромках и расхождение горизонта с PT:**
   - Двухзонный анти-алиасный `cloud_sun_depth`: `0..5.2 км` чёткий 3D-марш (`6` шагов, `5` на `>15 км`) + `5.2..20 км` (на низком солнце) 3 гладких 2D-тапа `sample_cloud_sun_macro_2d` по `colortex8` (убраны `5–8 км` алиасные 3D-шаги!).
   - Переиспользование `lv_beam` строго только внутри `fine` (`in_fine_lv`, `f_edge <= 0.42`, `lv_beam < 0.22 || view_trans < 0.32`) — никогда не подменяет `sun_tau` на грубом `750 м` каскаде!
   - Направленный физический `cloud_horizon_incident_fallback` с фазовой функцией малократного рассеяния по `dot(dir, light)` (`g = 0.34`, `ms_scale = 0.82`): на 256 SPP PT (`800×450`, `!CLOUDS_CIRRUS`) получено `Sunset_Away = 3.93%`, `Sunset_Side = 5.35%`, `Cumulus_Facing = 6.97%`, `Day18_Undul_Low = 6.99%`, `Day17_Streets = 9.44%`, `Sunset_Facing = 9.82%`, `darkEdge(<0.72) = 0.0%–0.2%`!
4. **GPU-оптимизации всей облачной подсистемы (включая `d0_sky_map` и `cloud_scatter`):**
   - `d0_sky_map.fsh` (`PROGRAM_DEFERRED0`, `192×108`): быстрый марш (`steps = 16`, `skin = 72 м`, `4` sun-шага) → `0.72–0.84 мс → 0.17–0.35 мс`.
   - `cloud_scatter.csh`: fine-сетка **`96×96×24`** (`83.3 м`, в `2.07×` меньше вокселей, внутри существующего `128×128×56` без смены `shaders.properties`), `Wave32 (8,4,1)`, темпоральная амортизация coarse **4 итерации/кадр** на warm-кадрах (пропуск `pass 1..4` по `cloud_state_meta.x`, все 8 на cold-start/скачках), 1 центральная пара в `pass 9` (`Code Size: 59.9→26.1 КБ`), `RAYS = 8/8/16`, пропуск `moment` и `exp()` на пустых вокселях, адаптивный `N ∈ [10..28]` (`gr = 1.11`) в `compute_beam_world`.
   - `d1_clouds`: coarse-to-fine проба пустого воздуха (`2.2 × skin`), 1-tap LUT в sun/scatter/probe/fractus (4-tap bilinear сохранён на основном луче!), `skin = 28 м` (`growth = 1.18`), `tricubic < 4.5 км`, `P2.5d < 6 км`, 1-tap `fractus < 7.5 км`.

5. **Переделка грозовых наковален (`Cumulonimbus incus`) и весов погоды (Этап 2.6 — ПРИНЯТ):**
   - `clouds_storm_cell` в `coverage_map.glsl`: разреженная повёрнутая `34×34 км` сетка (`2×2`, `0` выборок текстур) — `1–3` изолированных шторма на всё небо вместо `75` пятен (`41.7% → 4.1%` верхнего яруса).
   - `hzd_cb_incus_coarse` в `density.glsl`: непрерывная 3D-башня + клиновидная волокнистая наковальня без `pow(g, 0.05)`, затирания `base = 0.75` и 3-таповых ступенек; восстановлен `cloud_column_is_empty` для верхних `39%` неба вне ячеек `Cb`.
   - `clouds.glsl`: сухие фронты наращивают `profile_towering`, наковальни на сухом фронте — только редкие одиночные при сильном фронте (`anvil ≤ 0.52`), ночные фронты переведены на `profile_broken_overcast`.
   - Добавлен переиспользуемый CLI-стенд **`tools/cloud_eval/bench.py`** (`gpu`, `ablate`, `audit`, `render`).

### Текущий GPU-профиль (RX 6800 XT, `1080p`, Wave32, `TDP макс = 230W`, `tools/cloud_eval/bench.py gpu`)
*Standalone Iris-эквивалентные пасы (`p0 + p1Sh + d0 + scW + 0.55 * d1`):*

| Сцена | `p0` | `p1Sh` (`512²`) | `d0` (`192×108`) | `scW` (`96×96×24`) | `d1_TU2` (`960×540`) | `d1_TU3` (`640×360`) | **Game `TU=2`** | **Game `TU=3`** | TDP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Day10_Cumulus` | `0.04` | `0.20` | `0.32` | `0.38` | `3.34` | `1.80` | **`2.77 мс`** | **`1.92 мс`** | `212W` |
| `Day10_Sunset` | `0.04` | `0.48` | `0.34` | `0.41` | `3.27` | `1.79` | **`3.06 мс`** | **`2.25 мс`** | `210W` |
| `Day11_Clear` | `0.00` | `0.03` | `0.03` | `0.07` | `0.05` | `0.03` | **`0.17 мс`** | **`0.16 мс`** | `198W` |
| `Day15_Rain` | `0.04` | `0.20` | `0.27` | `0.35` | `2.95` | `1.61` | **`2.49 мс`** | **`1.76 мс`** | `207W` |
| `Day16_Storm` | `0.05` | `0.22` | `0.43` | `0.55` | `4.41` | `2.36` | **`3.68 мс`** | **`2.55 мс`** | `212W` |
| `Day16_StormSun` | `0.05` | `0.43` | `0.44` | `0.73` | `4.25` | `2.35` | **`3.99 мс`** | **`2.94 мс`** | `212W` |
| `Day20_MultiZ` | `0.07` | `0.22` | `0.43` | `0.40` | `4.39` | `2.33` | **`3.53 мс`** | **`2.39 мс`** | `211W` |

### История неудачных тупиков (НЕ ПОВТОРЯТЬ!)
- **v1:** плоский 2.5D блин + `385 м` тайл + `pow(d, 0.45)` → полосы-обои и плоский серый потолок.
- **v2 / `pmndrs/clouds` `P9-B/C`:** дискретные аналитические 2D-эллипсы (`cellDome` / `cf_massif_layer`) → мультяшные «пупляхи».
- **Деление мировой координаты `adv` на пространственно ИЛИ временно меняющийся `bank_scale` / `stretch`:** на больших `world_xz`/`world_age` вызывает фазовый срыв (рваные зубцы на границах ячеек и дёрганый «таймлапс» при смене погоды!). **Смешивать только готовые выходы константных архетипов!**
- **Завязка облаков на real-time `wetness` (`wetnessHalfLife`):** продолжает дрейфовать минутами даже при замороженных тиках MC. **Для облаков использовать только `rainStrength` и `thunderStrength`!**
- **1D `cos(...)` волны в `A3`/`B2–B3`:** рисуют искусственные параллельные «рельсы/сосиски». **Только непериодический анизотропный fBm!**
- **Динамическая индексация `const vec2 G[16]` на RDNA2:** вызывает scratch-spill (`+6 мс`). **Только безветвящийся bit-hash!**
- **Канал `noisetex.b`:** белый шум (`dx_std = 0.448`), вызывает шипы на крышах. Использовать только гладкие `noisetex.rga`!
- **Переиспользование `lv_beam` на грубом `750 м` каскаде ИЛИ 3D-шаги `cloud_sun_depth` по `5–8 км` на низком солнце:** даёт случайные тёмные пятна на освещённых кромках средних/дальних облаков. **Только fine-only `lv_beam` + двухзонный `cloud_sun_depth` (`0..5.2 км` 3D + `5.2..20 км` 2D macro)!**
- **1-tap LUT на основном луче / `textureGather` вместо 4-tap `texelFetch`:** 1-tap на основном луче даёт горизонтальный бандинг, а `textureGather` на RDNA2 нагружает TA/TC-пайп и чуть медленнее. **Оставлять 4-tap `texelFetch` на основном луче и 1-tap только в `sun_depth`/`scatter`/`probe`/`fractus`!**
- **Дублирование `n3_density_*` в несколько копий в `d1_clouds`:** раздувает I-cache (`94→111 КБ`) и замедляет `Rain`. Держать единую точку вызова!
- **Сравнение с шумным `64 SPP` PT:** в шторме/закате шум 64 SPP искажает визуал и `p10`/`darkEdge`. Для визуальной и числовой сверки с PT использовать **≥ 192–256 SPP** (и `!CLOUDS_CIRRUS` при числовой сверке нижнего яруса).

---

## 3. Что делать дальше (для агента в новой сессии)

### Ближайший шаг — Приёмка Этапа 2.5 и коммит
1. **Дождаться обратной связи пользователя** по листам `stage2_5_pt256_vs_rt_sunset_360.png` / `stage2_5_pt256_vs_rt_edges_midfar.png`, живому FPS (ориентир 85–100 FPS как до `930523493372594847d23ce2d8e0090466d9c4f5`), новому плотному дождю и плавности транзишна погоды в Minecraft.
2. **Если ещё нужны правки визуала/FPS:**
   - При необходимости дожать `d1_clouds` (проверить `TU=3` на Ultra vs `TU=2`, или профилировать в живом MC через `profile_frames` остальные не-облачные пассы, если узкое место уже вне облаков).
   - Проверить `Day16_Storm` с 256 SPP PT, если понадобятся правки шторма.
3. **После приёмки пользователем:**
   - Закоммитить все правки Этапа 2.2–2.5 (10 файлов + этот план).
   - Согласовать с пользователем сетку профилей **`Low / Medium / High / Ultra / Screenshot`** в `shaders/shaders.properties`.

### Финальный этап — Этап 3 (Шаг 4): Удаление временного LES, чистка меню/профилей и полная валидация
*(Запускать ТОЛЬКО после приёмки и коммита Этапа 2!)*
1. **Спрятать тестовые якоря `Day 10..20`** за выключенным `#define CLOUDS_DEBUG_DAY_ANCHORS` в [clouds.glsl](../../../shaders/include/weather/clouds.glsl) (чтобы в обычной игре дни 10–20 были случайными).
2. **Удалить временный LES:** убрать `#ifdef CLOUDS_PHASE1_LES` из `density.glsl` / `troposphere.glsl` / `cloud_scatter.csh`, убрать `customTexture.les_water_tex` из `shaders/shaders.properties` и удалить `rm shaders/image/tmp_les_1440.dat`.
3. **Синхронно почистить меню и применить утверждённые профили `Low..Screenshot`** (`shaders/settings.glsl` — читать только через `grep`!, `shaders/shaders.properties`, `shaders/lang/en_US.lang`):
   - убрать мёртвую `CLOUDS_VOLUMETRIC_AMBIENT_STEPS` (единственный текущий фейл `properties_lint.py`!) и другие неиспользуемые опции, сохранив `#ifdef`-декои для булевых опций Iris.
4. **Полный прогон проверок:**
   - `bash tools/shadercheck/run_checks.sh` → `matrix.py` = **0 ошибок** (все измерения `world0`/`world-1`/`world1`, `TAA`/`TAAU`, `VL`, `DISTANT_HORIZONS`/`VOXY`), `properties_lint.py` = **OK**;
   - `Suite.verify()` → `drift = 0`;
   - живой Minecraft (`viewfinder`): `Iris reload`, `find_nan_source` = **0 NaN/Inf**, `profile_frames`;
   - финальные листы **`PT 256 SPP` | `Новый RT`** (по 2–3 сцены на лист, `800×450` на плитку) + таблица GPU мс + TDP → финальный коммит после подтверждения пользователя.

---

## 4. Справка по ключевым файлам, скриптам и командам
- **Локальные фото-референсы (`A1`–`F4`):** `docs/research/cloud-photo-references.md` и `docs/research/cloud_refs/`
- **Универсальный CLI-стенд замеров/абляции/аудита/рендеров:** `tools/cloud_eval/bench.py` (`gpu`, `ablate`, `audit`, `render`)
- **Канонические сцены и офлайн-стенд:** `tools/cloud_eval/scenes.py`, `tools/offline/clouds.py` (`Suite(r, use_scatter=True)`, fine dispatch `(12, 24, 24)` под `96×96×24`), `tools/offline/clouds_pt.comp`
- **Последние контрольные листы (`tools/cloud_eval/les/scratch/`):**
  - `stage2_5_pt256_vs_rt_sunset_360.png` (256 SPP PT vs New RT — Sunset Facing / Away / Side, `800×450`)
  - `stage2_5_pt256_vs_rt_edges_midfar.png` (256 SPP PT vs New RT — Cumulus Facing / Day17 Streets / Day18 Undulatus Low Sun)
  - `stage2_3_new_rain_and_broken_overcast.png` (Dry Broken Overcast vs New Solid Rain, Stratocumulus vs Storm)
  - `stage2_2_rt_old_vs_new.png` (Stage 2.1 vs Stage 2.2 RT regression check)
- **Окружение и замер TDP / ACO stats (RX 6800 XT):**
```bash
export PHOTON_GPU=1 SHADER_ROOT="$PWD/shaders" NO_INJECT=shadowtex0
PY="${PHOTON_PYTHON:-$HOME/.cache/photon-offline/bin/python}"
python3 tools/shadercheck/check.py /world0/deferred1.fsh frag
python3 tools/shadercheck/properties_lint.py
# Mesa ACO VGPR / Max Waves / Spills:
AMD_DEBUG=cs,stats "$PY" <script.py> 2>&1 | grep -iE "Shader Stats"
# GPU Power (uW -> W, max 230W) & Busy %:
cat /sys/class/drm/card1/device/hwmon/hwmon4/power1_average /sys/class/drm/card1/device/gpu_busy_percent
```
