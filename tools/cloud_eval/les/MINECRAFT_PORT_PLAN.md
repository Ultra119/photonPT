# Handoff & План развития объёмных облаков Photon (актуально на 25.12.2026)

> **Старт для нового агента:** Прочитай этот документ целиком + `.agents/skills/photon-pt/SKILL.md`, затем проверь `git status --short` и `git log -3 --oneline`.
> **Текущее состояние дерева:** ветка `copy-arena`, коммит `eb2c10f` (`Improve fractus cloud lighting`, поверх `52f58be Add mesoscale cloud weather patterns`) + **незакоммиченные рабочие правки Этапа 2** (все 100% безпотерьные GPU-оптимизации в `coverage_map.glsl`, `density.glsl`, `scatter_clipmap.glsl`, `troposphere.glsl`, `cloud_scatter.csh`, `cloud_shadows.glsl`). Коммит делать только после подтверждения пользователя.
> **Утверждённый масштаб/высота:** пользователь утвердил реалистичные `CLOUDS_SCALE = 1.0` и `CLOUDS_VOLUMETRIC_ALTITUDE = 1500.0` (оставляем их).

---

## 1. Жёсткие правила пользователя (соблюдать БЕЗ ИСКЛЮЧЕНИЙ)

1. **СКРИНЫ НЕ АНАЛИЗИРОВАТЬ САМОМУ И НЕ ПРОВЕРЯТЬ ЦИФРЫ ПО СКРИНАМ!** При пулле любых скриншотов (из `viewfinder` или офлайн-рендеров) **НЕ открывать их `read_file`, НЕ оценивать визуал словами, НЕ снимать метрики с PNG-скринов** — просто сохранить в `tools/cloud_eval/les/scratch/` + оформить артефакт и отдать напрямую пользователю на просмотр.
   - Для собственной диагностики используй **только** `check.py`, `Suite.verify()`, 3D-аудит геометрии/плотности (`sample_geometry_grid`), `find_nan_source`, аппаратные GPU-замеры (`GL_TIME_ELAPSED` / `profile_frames` + TDP от `230W` макс через `/sys/class/drm/card1/device/hwmon/hwmon4/power1_average`), `AMD_DEBUG=cs,stats` (VGPRs / Max Waves / Spills) и линейные HDR-буферы PT vs RT.
   - **Не гоняй PT на каждом чихе** — для визуальных A/B-правок достаточно быстрого RT vs RT, а PT оставлять только на крупные световые проверки или финальный чек.
2. **Старый `shaders/include/sky/clouds/troposphere.glsl` НЕ читать** (не лезть в `git show` до Фазы 1).
3. **Поверхность, края и принятую физику UCLA-LES из `b22b8fe` (v3) НЕ ЛОМАТЬ!**
   - **Сохраняем нетронутыми:**
     - Двухкаскадный физический солвер `cloud_scatter.csh` + `scatter_clipmap.glsl` (`128×128×28` fine `8×8 км` + `64×64×16` coarse `48×48 км` в `bufferObject.5` SSBO + двухпотоковый горизонт `>23 км`) и транспорт в `troposphere.glsl`.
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

### 2.2. Этап 2 — Часть 1: Аудит и безпотерьные оптимизации (незакоммиченные правки поверх `eb2c10f`)
Уже внедрено и проверено (`check.py = 0`, `Suite.verify = 0 drift`, 3D-аудит `clip = 0.00%` по всем 11 якорям, `find_nan_source` в живом MC = `0 NaN/Inf`):
1. **Убран 10-кратный статический инлайнинг `clouds_world_weather_field`** из `sample_clouds_coverage_map` (`colortex8` уровня 3 уже покрывает `±127 км > 100 км`) → время компиляции `38 с → 2 с`, `d1_clouds` сжался до **`128 VGPR / 0 спиллов / 4 Max Waves (Wave32)`**.
2. **`cf_perlin2` переведён на безветвящийся 8-направленный bit-hash градиент `cf_grad_dot`** (`0 cos/sin`, `0` динамически индексируемых массивов → `0` scratch-спиллов).
3. **`sample_cloud_ndf`, `clouds_storm_mask` и `fractus jit` переведены с `cf_pfbm` на 1 аппаратную билинейную выборку `noisetex.rga`** (`noise.png` `512×512`: `R/G/A` — готовый гладкий Перлин `dx_std = 0.014..0.037`, канал `B` не трогаем — он белый шум!). Это сняло **45–56% времени `d1_clouds`** и **~2× в `cloud_scatter`**.
4. **Починен консервативный пропуск пустого пространства (`fine_miss` было `75.6` шагов/пиксель!):**
   - По точному замеру `colortex7` (`max(base) = 0.8991`), любое `cov <= 0.085` математически даёт `P == 0` → ранний выход в `sample_cloud_ndf`, `cloud_column_is_empty`, `hzd_fractus_density`, `sample_cloud_sun_density`.
   - `troposphere_view_interval` использует активный потолок `troposphere_scatter_depth()`, а `cloud_column_is_empty` учитывает точную таблицу `hzd_lut_hmax(u_top)` (+ консервативный пропуск ниже `55%` в шторме).
   - Порог `coarse = max(..., cloud_skin_step * 1.8)` убрал вырождение шага на тонких слоях `Day15_Rain`.
5. **Дедупликация и ранние выходы:**
   - В `hzd_coarse_eval` убраны дубли `top_v`/`pk` (в 2× меньше `texelFetch` по LUT);
   - Солнечный тап `i == 0` (`sample_cloud_sun_density`) использует `detail_mode = 1` (чистая эрозия `Nubis³` без `tricubic`/`P2.5d`/`fractus`);
   - В `hzd_fractus_density` добавлен ранний выход по полосе высот до LUT/3D-выборок + переиспользование `n0`;
   - В `sample_fine_light_volume` / `sample_coarse_ssbo_trilinear` убран 4-кратный инлайнинг, снижены лайв-VGPR, добавлен пропуск 8 выборок моментов при `field.a <= 1e-5`;
   - В `cloud_scatter.csh` (`sample_cell_water_world`) пары `(h - hz, h + hz)` делят один `sample_cloud_ndf`;
   - Мгновенный ранний выход в ясные/верхнеярусные дни (`Day 11/19`) во всех пассах (`0.18–0.25 мс` суммарно!).

### Текущий GPU-профиль (RX 6800 XT, `TDP макс = 230W`, загрузка выросла с `66%` до `90–100% TDP`!)
*Standalone 1:1 замеры (`100%` неба без окклюзии террейном; в реальной игре ~45–50% закрыто землёй → `d1_clouds` примерно на 35–45% ниже):*

| Сцена | `prep+shdw+filt` (`512²`) | `cloud_scatter` (`a..m`) | `d1_clouds` `TU=2` (`960×540`) | `d1_clouds` `TU=3` (`640×360`) | **Σ `TU=2` (100% неба)** | **Σ `TU=3` (100% неба)** | **Оценка в игре (~50% неба) `TU=2` / `TU=3`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Day10_Cumulus` | `0.51` | `0.90` | `5.20` | `3.02` | **`6.61 мс`** *(было ~20)* | **`4.43 мс`** | **`~4.0 / ~2.9 мс`** |
| `Day10_Sunset` | `0.95` | `0.95` | `4.37` | `2.45` | **`6.27 мс`** *(было ~21)* | **`4.35 мс`** | **`~4.1 / ~3.1 мс`** |
| `Day11_Clear` | `0.07` | `0.13` | `0.05` | `0.03` | **`0.25 мс`** *(было ~2.1)* | **`0.23 мс`** | **`~0.2 / ~0.2 мс`** |
| `Day15_Rain` | `0.53` | `1.79` | `6.51` | `3.34` | **`8.83 мс`** *(было ~22)* | **`5.66 мс`** | **`~5.6 / ~4.0 мс`** |
| `Day16_Storm` | `0.47` | `2.64` | `7.97` | `4.39` | **`11.08 мс`** *(было ~34)* | **`7.50 мс`** | **`~7.1 / ~5.3 мс`** |
| `Day20_MultiZ` | `0.45` | `0.61` | `5.53` | `3.28` | **`6.59 мс`** *(было ~29)* | **`4.34 мс`** | **`~3.8 / ~2.7 мс`** |
| `Day24_Night` | `0.08` | `0.15` | `0.29` | `0.16` | **`0.52 мс`** *(было ~2.5)* | **`0.39 мс`** | **`~0.4 / ~0.3 мс`** |

**Текущая абляция оставшихся `5.2–8.0 мс` внутри `d1_clouds` (`TU=2`, 960×540, TDP `238–267W`):**
- `NO_SUN_DEPTH`: `-2.03` (`Day10`) / `-4.08` (`Rain`) / `-4.74` (`Storm`) / `-2.07` (`Multi`) — **`SUN_STEPS_6`**: `-0.80 / -1.60 / -1.94 / -0.85 мс`
- `NO_FRACTUS`: `-0.87` (`Day10`) / `-1.41` (`Rain`) / `-1.32` (`Storm`) / `-0.94` (`Multi`)
- `NO_TRICUBIC`: `-0.83` (`Day10`) / `-0.90` (`Rain`) / `-1.34` (`Storm`) / `-0.28` (`Multi`)
- `SKIN_36M_1.15`: `-0.73` (`Day10`) / `-1.84` (`Rain`) / `-1.64` (`Storm`) / `-0.73` (`Multi`)
- `NO_LIGHT_VOL`: `-0.40` (`Day10`) / `-0.64` (`Rain`) / `-0.82` (`Storm`) / `-0.20` (`Multi`)
- `NO_P25D`: `-0.12` / `-0.27` / `-0.28` / `-0.07 мс`

### История неудачных тупиков (НЕ ПОВТОРЯТЬ!)
- **v1:** плоский 2.5D блин + `385 м` тайл + `pow(d, 0.45)` → полосы-обои и плоский серый потолок.
- **v2 / `pmndrs/clouds` `P9-B/C`:** дискретные аналитические 2D-эллипсы (`cellDome` / `cf_massif_layer`) → мультяшные «пупляхи».
- **Деление мировой координаты `adv` на пространственно меняющийся `bank_scale(pos)` / `stretch(pos)`:** на больших `world_xz`/`world_age` взрывает частоту шума в 20–100× → рваные зубцы на границах ячеек. **Смешивать только выходы!**
- **1D `cos(...)` волны в `A3`/`B2–B3`:** рисуют искусственные параллельные «рельсы/сосиски» до горизонта. **Только непериодический анизотропный fBm!**
- **Динамическая индексация `const vec2 G[16]` на RDNA2:** вызывает scratch-spill (`+6 мс`). **Только безветвящийся bit-hash!**
- **Канал `noisetex.b`:** белый шум (`dx_std = 0.448`), вызывает шипы на крышах. Использовать только гладкие `noisetex.rga`!

---

## 3. Что делать дальше (для агента в новой сессии)

### Ближайший шаг — Этап 2 (продолжение): выжать максимум БЕЗ потерь качества + согласовать рычаги и профили
Пользователь считает, что ещё можно заметно выжать чисто оптимизациями без видимых потерь качества. Главные неисследованные резервы (проверить с `AMD_DEBUG=cs,stats` + `GL_TIME_ELAPSED` + TDP от `230W`):
1. **Снизить VGPR `d1_clouds` со `128` (`Max Waves: 4`) до `≤ 96` (`Max Waves: 5–6`) и уменьшить `Code Size` (`100 КБ`)**:
   - Вынести чистую макро-функцию `n3_density_macro` (без `detail_mode`, `tricubic`, `P2.5d`, `fractus`, `Nubis³`) для `cloud_sun_depth` (`i >= 1`), `cloud_scatter.csh` (`pass 0`/`9`, где `Code Size` сейчас `146 КБ`!), `cloud_shadows.glsl` и `d0_sky_map.fsh`.
   - Посмотреть в `d1_clouds` / `troposphere.glsl`, что держит 128 VGPR (например, `hzd_lut_r/g/b`, `hzd_cubic3`, `P2.5d` `hzd_coarse_eval` + `cloud_sun_depth` в одном цикле).
2. **Ускорить 12–20 ручных `texelFetch` по `cloud_profile_lut` (`64×64`)** (вызывается на КАЖДОМ первичном шаге и на КАЖДОМ из 10 солнечных шагов!):
   - Проверить: сколько мс стоит `hzd_lut_r/g/b` (12–20 `texelFetch` на вызов `hzd_coarse_eval` × 11 вызовов на лит-шаг)?
   - В `cloud_sun_depth` (`i >= 1`) и `cloud_scatter.csh`: попробовать 2-tap линейную интерполяцию по `v` (или 1-tap `texelFetch` на `64×64` LUT, точность `1.5%` — сравнить с PT!).
   - Проверить, можно ли переложить `cloud_profile_lut` или оптимизировать `hzd_lut` без потери гладкости (например, `u_top` / `u_bot` постоянны по высоте — `pk` и `ix0/ix1/fx` считаются 1 раз на столбец, а не 3×4 раз!).
3. **Ускорить `cloud_sun_depth` (`2.0–4.7 мс`!) без видимой потери качества:**
   - В `cloud_sun_depth` на шагах `i >= 1`: сейчас каждый шаг делает `sample_cloud_ndf` + `sample_cloud_spatial_shape` + `hzd_coarse_eval` (12–20 LUT fetches) + `colortex7`! Проверить ранний выход по высоте `h >= top_bound` (`cloud_column_is_empty` или `hzd_lut_hmax(w.y)`) ДО `sample_cloud_ndf`/`colortex7`!
   - Оценить адаптивный ранний выход в `cloud_sun_depth` или мягкое снижение числа шагов на глубоких (`integral.transmission < 0.25`) или дальних (`cam_dist > 15 км`) шагах первичного луча!
   - Проверить `sample_coarse_ssbo_bilinear` (4-tap XY) vs `trilinear` (8-tap) на дальних шагах (`c_edge` / `cam_dist > 8 км`).
4. **Ускорить `cloud_scatter.csh` на `Day16_Storm` (`2.64 мс`) и `Day15_Rain` (`1.79 мс`)**:
   - Посмотреть разбивку `c_in / c_8 / f_in / f_3` и `local_size = (4, 4, 2)` (Wave32) vs `(4, 4, 4)` (Wave64 — сейчас ACO компилирует `cloud_scatter.csh` как `W64`!).
   - Проверить пропуск пустых колонок в `compute_beam_world` (`pass 0` и `pass 9`) и адаптивное число шагов `compute_beam_world` (сейчас жёстко `N = 40` даже при малом `max_dist`!).
5. **Ускорить `hzd_fractus_density` (`0.87–1.41 мс`) без потери вида:**
   - Сейчас `hzd_fractus_density` проверяется на КАЖДОМ пустом шаге ниже `32%` (даже если `h_m` заведомо выше `max_min_h` или ниже `bottom`!). Быстрый скалярный тест по `h_m` до `sample_cloud_weather_world(p1/p2)` + кэширование `w` из `n0`.
6. **Ускорить `draw_troposphere_clouds` на `Day15_Rain` / `Day16_Storm` (основной цикл):**
   - Сейчас при `integral.transmission <= 0.25` шаг растёт (`cloud_deep_growth = 1.65`), а пока `transmission` падает с `1.0` до `0.25` внутри плотного дождя/шторма, луч делает много мелких шагов `skin = 18 м` с полным `cloud_sun_depth` на каждом! Посмотреть статистику `lit_hits` и `tr` на `Rain`/`Storm` и проверить `d0_sky_map.fsh` (`deferred.fsh`) по GPU мс.
7. **После выжимания безпотерьных оптимизаций:**
   - Показать пользователю обновлённую таблицу GPU мс + TDP (по всем пассам + в живом MC через `profile_frames` с замороженными тиками) + RT vs RT (чтобы убедиться, что картинка не деградировала).
   - Согласовать с пользователем оставшиеся рычаги (если ещё > `4.0 мс`) и финальную сетку профилей **`Low / Medium / High / Ultra / Screenshot`**.

### Финальный этап — Этап 3 (Шаг 4): Удаление временного LES, чистка меню/профилей и полная валидация
*(Запускать ТОЛЬКО после приёмки Этапа 2!)*
1. **Спрятать тестовые якоря `Day 10..20`** за выключенным `#define CLOUDS_DEBUG_DAY_ANCHORS` в [clouds.glsl](../../../shaders/include/weather/clouds.glsl) (чтобы в обычной игре дни 10–20 были случайными).
2. **Удалить временный LES:** убрать `#ifdef CLOUDS_PHASE1_LES` из `density.glsl` / `troposphere.glsl` / `cloud_scatter.csh`, убрать `customTexture.les_water_tex` из `shaders/shaders.properties` и удалить `rm shaders/image/tmp_les_1440.dat`.
3. **Синхронно почистить меню и применить утверждённые профили `Low..Screenshot`** (`shaders/settings.glsl` — читать только через `grep`!, `shaders/shaders.properties`, `shaders/lang/en_US.lang`):
   - убрать мёртвую `CLOUDS_VOLUMETRIC_AMBIENT_STEPS` (единственный текущий фейл `properties_lint.py`!) и другие неиспользуемые опции, сохранив `#ifdef`-декои для булевых опций Iris.
4. **Полный прогон проверок:**
   - `bash tools/shadercheck/run_checks.sh` → `matrix.py` = **0 ошибок** (все измерения `world0`/`world-1`/`world1`, `TAA`/`TAAU`, `VL`, `DISTANT_HORIZONS`/`VOXY`), `properties_lint.py` = **OK**;
   - `Suite.verify()` → `drift = 0`;
   - живой Minecraft (`viewfinder`): `Iris reload`, `find_nan_source` = **0 NaN/Inf**, `profile_frames` → **≤ 4.0 мс макс**;
   - финальный парный PNG-лист **`PT (Эталон)` | `Новый RT` | `Живой Minecraft`** + таблица GPU мс + TDP → финальный коммит после подтверждения пользователя.

---

## 4. Справка по ключевым файлам, скриптам и командам
- **Локальные фото-референсы (`A1`–`F4`):** `docs/research/cloud-photo-references.md` и `docs/research/cloud_refs/`
- **Канонические сцены и офлайн-стенд:** `tools/cloud_eval/scenes.py`, `tools/offline/clouds.py` (`Suite(r, use_scatter=True)`), `tools/offline/clouds_pt.comp`
- **Последние контрольные листы (`tools/cloud_eval/les/scratch/`):**
  - `stage1_new_modes_day_sunset.png` (Clear, Upper Only, A3 Streets, B2/B3 Undulatus)
  - `stage1_multizone_day20_360.png` (Day 20 360° + Far-Origin + Night)
  - `stage1_horizon_regression_check.png` (6 базовых пресетов без H5 Ring)
  - `stage1_distant_shadows_pt_vs_rt.png` (PT 128 SPP vs New RT по дальним теням и грозе)
  - `stage1_storm_fractus_old_vs_new_rt.png` (Old vs New RT Fractus под штормом)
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
