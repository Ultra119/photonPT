# Handoff & План развития объёмных облаков Photon (актуально на 25.12.2026)

> **Старт для нового агента:** Прочитай этот документ целиком + `.agents/skills/photon-pt/SKILL.md`, затем проверь `git status --short` и `git log -2`.
> **Текущее состояние дерева:** ветка `copy-arena`, коммит `dc3e6ca` (7 базовых HZD-пресетов с длинными грядами по стоку + credits в `README.md`) + **незакоммиченные рабочие правки** поверх него (фикс `clouds_pt.comp` / `clouds.py`, фиксы освещения `cloud_scatter.csh` / `troposphere.glsl`, фикс кольцевых полос сверху в `troposphere.glsl` / `density.glsl`). Коммит делать только после подтверждения пользователя.
> **Внимание по масштабу/высоте (временный тест!):** в `shaders/settings.glsl` сейчас выставлены реалистичные тестовые `CLOUDS_SCALE = 1.0` и `CLOUDS_VOLUMETRIC_ALTITUDE = 1500.0` (раньше было `10.0` и `1800.0`) — согласовать на Шаге 2.5.

---

## 1. Жёсткие правила пользователя (соблюдать БЕЗ ИСКЛЮЧЕНИЙ)

1. **СКРИНЫ НЕ АНАЛИЗИРОВАТЬ САМОМУ И НЕ ПРОВЕРЯТЬ ЦИФРЫ ПО СКРИНАМ!** При пулле любых скриншотов (из `viewfinder` или офлайн-рендеров) **НЕ открывать их `read_file`, НЕ оценивать визуал словами, НЕ снимать метрики с PNG-скринов** — просто сохранить в `tools/cloud_eval/les/scratch/` + оформить артефакт и отдать напрямую пользователю на просмотр.
   - Для собственной диагностики используй **только** `check.py`, `Suite.verify()`, 3D-аудит геометрии/плотности (`sample_geometry_grid`), `find_nan_source`, `profile_frames` и линейные HDR-буферы PT vs RT.
2. **Старый `shaders/include/sky/clouds/troposphere.glsl` НЕ читать** (не лезть в `git show` до Фазы 1).
3. **Поверхность, края и принятую физику UCLA-LES из `b22b8fe` (v3) НЕ ЛОМАТЬ!** Пользователь жёстко подтвердил: принятая физика LES и детали/края нравятся.
   - **Сохраняем нетронутыми:**
     - Двухкаскадный физический солвер `cloud_scatter.csh` + `scatter_clipmap.glsl` (`128×128×28` fine `8×8 км` + `64×64×16` coarse `28×28 км` в `bufferObject.5` SSBO + горизонт >13.4 км) и транспорт в `troposphere.glsl`.
     - Официальный 128³ шум `shaders/image/cloud_shape.dat` (`colortex6`, `NubisVoxelCloudNoise`: `R/G` Curly-Alligator, `B/A` Alligator) — `GP7/b22b8fe` `ValueErosion` поверхности и `F1 Fractus`.
     - **UCLA-LES адиабатическую кривую плотности** (`lwc = d * (0.38 + 0.62 * d) * adiabatic`, `extinction ≈ 0.115` — **НИКАКОГО** `pow(d, 0.45)`, **НИКАКИХ** искусственных затемнителей вроде `stormDark`!).
     - Базовая 3D-текстура формы `shaders/image/cloud_detail.dat` (`colortex7`, `128³ RGBA8`, `2×2×2` SS): Guerrilla HZD Perlin-Worley (`R`) + 3 октавы Worley fBm (`G/B/A`).
     - Таблицы профилей `Nubis Evolved` в `shaders/image/cloud_profile_lut.dat` (`customTexture.cloud_profile_lut`, `64×64 RGBA8`, `16 КБ`, `0` новых слотов `image.*`, ручной 4-tap bilinear в `density.glsl`).
4. **Только Iris** (`CUSTOM_IMAGES`, `COMPUTE_SHADERS`, `SSBO`). Лимит `image.*` — **строго ≤ 16** (сейчас `14/16` в норме, `15/16` с `GI_DEBUG`).
5. **Целевой бюджет GPU:** **≤ 4.0 мс макс** на RX 6800 XT суммарно на всю облачную подсистему.
6. **Границы правок:**
   - **НЕ трогать:** игровую автоэкспозицию, баланс белого, тонмаппер; верхние слои (`altocumulus.glsl`, `cirrus.glsl`, `noctilucent.glsl`) — оставлять совместимыми.
   - **Временный `#define CLOUDS_PHASE1_LES`** и `shaders/image/tmp_les_1440.dat` (`customTexture.les_water_tex`) удалить только в самом конце (Шаг 4).
   - **Не трогать** `.gitignore` и `docs/research/cloud_refs/`. Новые коммиты делать только после приёмки / по запросу пользователя.

---

## 2. Что уже сделано и проверено (актуальный чекпоинт)

### 2.1. 7 базовых HZD-пресетов + длинные собранные гряды по стоку
- **[parameters.glsl](../../../shaders/include/sky/clouds/parameters.glsl), [profiles.glsl](../../../shaders/include/weather/profiles.glsl), [clouds.glsl](../../../shaders/include/weather/clouds.glsl):**
  - Перенесены 7 канонических HZD/N17-пресетов (`WEATHER_STATES` + `LAYOUT_PRESETS.scattered` + геометрия `STORM_PRESET`) без новых текстур и varying-слотов (упаковано через `pack_cloud_morph` в `organization.xyz`).
  - Единый базовый слой **`3500 м × CLOUDS_VOLUMETRIC_THICKNESS`** для всех негрозовых пресетов (`maxHeight` из `WEATHER_STATES` работает 1-в-1 без двойного масштабирования); в `storm` потолок расширяется до `CLOUDS_ANVIL_HEIGHT`.
  - Фиксированные тестовые якоря на `worldDay 10..16`:
    - `Day 10: cumulus` (сток, ~34% дней): редкие собранные вытянутые гряды (`bank_scale 1.65`, `bank_elong 0.60`, `cov3D = 14.2%`, `zt = 0.12/0.20/0.34`).
    - `Day 11: clear` (~18% дней): редкие лёгкие ленты (`1.55×`, `elong 0.52`, `cov3D = 8.5%`).
    - `Day 12: scattered` (~12% дней): сохранённый ячеистый HZD-профиль (`1.15×`, `maxHeight = 0.68`, `table_cu = 0.52`, `cov3D = 28.3%`, `zt = 0.07/0.28/0.49` — исправлен баг узких 3-км столбов!).
    - `Day 13: towering` (~16% дней): широкие мощные конвективные массивы (`1.95×`, `elong 0.48`, `cov3D = 24.6%`, `zt = 0.22/0.61/0.76`).
    - `Day 14: stratocumulus` (~14% дней): длинные волнистые валы (`1.55×`, `elong 0.72`, `cov3D = 63.1%`).
    - `Day 15: overcast` (~6% сухих + `rainStrength`): сплошной низкий покров (`cov3D = 92.2%`, post-gate `coverageBias +0.45`, без костыльного `cov_st`).
    - `Day 16: storm` (`thunderStrength`): Cb-ячейки + `anvilFlatten` (с `top_taper` **после** него → `clip = 0.0%`), `anvilDensityFix`, 4-tap сдвиг наковальни вниз по ветру.
  - Ночь (`dry_night_profile`): мягкий микс `clear / stratocumulus / редкий overcast`. `RANDOM_WEATHER_VARIATION` off: плавный выбор по влажности `clear → cumulus → stratocumulus → overcast`. `cirrus/veil` синхронизированы с `WEATHER_STATES`.
- **[coverage_map.glsl](../../../shaders/include/sky/clouds/coverage_map.glsl):** точный N17 (`footprint` 0 vs 1, `scattered`, post-gate `coverageBias`, анизотропное объединение вдоль ветра `bank_elong` / `bank_scale`, общая `clouds_storm_mask`).
- **[README.md](../../../README.md):** добавлены краткие credits по всем сторонним облачным техникам/ассетам (Guerrilla HZD/Nubis, Häggström, Jendersie & d'Eon, Sigg & Hadwiger, UCLA-LES, Takram / `pmndrs/clouds`).

### 2.2. Освещение, PT-эталон и фиксы артефактов (эта сессия)
- **Починен эталонный PT ([tools/offline/clouds_pt.comp](../../offline/clouds_pt.comp) + [tools/offline/clouds.py](../../offline/clouds.py)):**
  - Переведён на актуальный `density.glsl` (`cloud_view_density`, `sample_cloud_density`, `cloud_column_is_empty`, `troposphere_extinction`, `droplet_d = 12.0`).
  - Исправлен баг `pt_ratio_tracking_transmittance` (лимит `1024` шагов при `sigma_maj = 0.12` обрывал закатный луч на `8.5 км` и возвращал `0.0` → заменён на стратифицированный 1D-интеграл до `24 км`, убравший фейковую черноту на закате и Ratio-Tracking grain).
  - В `clouds.py` добавлен `#define CLOUD_HAS_SKY_RADIANCE` (выровнял офлайн-RT с живым `d1_clouds.fsh`).
- **Фиксы RT-освещения и геометрии ([density.glsl](../../../shaders/include/sky/clouds/density.glsl), [cloud_scatter.csh](../../../shaders/program/clouds/cloud_scatter.csh), [troposphere.glsl](../../../shaders/include/sky/clouds/troposphere.glsl)):**
  1. `troposphere_scatter_depth()`: 28/16 Z-слоёв светового объёма сжимаются под реальный активный потолок пресета (в 2–6× выше вертикальная точность баз/верхушек).
  2. Убраны `4×4×4` блочные «кляксы» по `brick_id` в `cloud_scatter.csh` → повоксельный сдвиг + `16` лучей в coarse (`12–16` в fine) + плавный переход неба на горизонте `smoothstep(-0.12, 0.12, z)`.
  3. Убран жёсткий воксельный порог `long_shadow`; `cloud_sun_depth` расширен плавно до `20 км` на низком солнце; откалиброван `cloud_horizon_incident_fallback` (`DAY10_HORIZON RelY: 13.3% → 7.4%`, `p50 = 1.00`, `>1.20: 28.3% → 5.4%`; `DAY13_TOWERING RelY: 12.3% → 10.5%`, `p50 = 0.99`; `DAY10_SUNSET RelY: 101% → 10.8%`).
  4. **Пофиксены кольцевые полосы сверху, режущие края облаков:** в `troposphere.glsl` увеличен `budget = max(int(ceil(steps)) * 6, 192)` + плавное расслабление `skin = min(skin * 1.04, coarse)` на полупрозрачных краях; в `density.glsl` исправлен `cloud_column_is_empty` (`max_min_h` вместо `0.0` в `hzd_column_top`).
- **Текущие проверки:**
  - `check.py` (Overworld `prepare`, `prepare1`, `prepare1_a..m`, `deferred`, `deferred1`, Nether, End) — **0 ошибок**;
  - `Suite.verify()` — **`max_drift = 0`, `max_cache_drift = 0.0`**;
  - `Iris reload_shaders` в живом Minecraft — **0 ошибок**;
  - 3D-аудит (`24×24 км`) — **`clip = 0.0%`** на всех 7 пресетах; линейный HDR — **0 NaN / Inf**.

### История неудачных тупиков (НЕ ПОВТОРЯТЬ!)
- **v1:** плоский 2.5D блин + `385 м` тайл + `pow(d, 0.45)` → полосы-обои и плоский серый потолок.
- **v2 / `pmndrs/clouds` `P9-B/C`:** дискретные аналитические 2D-эллипсы (`cellDome` / `cf_massif_layer`) + большой `edge_lift` → мультяшные «пупляхи» и «НЛО». **Никаких 2D-эллипсов!**
- **Экспериментальные `P2.6b flankBulge` и `P2.3c hzdTurrets`:** острые шипы на крышах (выключены).
- **Жёсткий порог `long_shadow = smoothstep(0.02, 0.16, beam_sim)` по 437-м coarse-вокселю:** рисовал резкие «кляксы» на шторме (убран).
- **Высокие башни (`maxHeight=1.0, table_cu=0.70`) на узких `1.78 км` островах (`scattered` v1):** давали «частые узкие столбы» (исправлено ограничением высоты `scattered` и `bank_scale 1.95` для `towering`).

---

## 3. Что делать дальше (для следующего агента)

### Ближайший шаг — Шаг 3.2: Приёмка фикса полос сверху + финальная доводка баз, дальних облаков и кастомных типов
1. **Проверить с пользователем фикс кольцевых полос сверху** (уже перезагружен в живой Minecraft) и собрать фидбек по листу `tools/cloud_eval/les/scratch/pt_vs_rt_vs_live_v2.png` (ушли ли «кляксы», как базы и дальние облака).
2. **Если пользователь подтвердит, что остаточное затемнение баз высоких облаков / дальних облаков (>13.4 км) всё ещё заметно:**
   - **Базы высоких облаков (`DAY13_TOWERING` `<0.80: 8.4%`):** в `cloud_scatter.csh` при выходе из цикла `MARCH_STEPS` с остаточным `tr > 0` внутри плотной башни (луч не вылетел через дно/крышу, а кончились шаги или граница клипмапа) не отдавать остаток `tr` тёмной земле (`1.0 - sky`) при `z < 0` — смешивать остаток с локальным `self.z / water` (энергосохраняющий замыкатель диффузии!).
   - **Дальние облака `>13.4 км` и шторм `p98 = 1.66`:** оценить расширение грубого каскада `CLOUD_COARSE_EXTENT` (например, `28 км → 48–56 км` или 3-й сверхдешёвый 2D-горизонт) vs согласование `cloud_horizon_incident_fallback` с `cloud_scatter.csh` по границе `c_edge = 0.42..0.48` (чтобы не было перепада яркости на `13.4 км`!).
   - Прогнать контрольный **PT (256 SPP) vs RT** (плюс `eval.py` на полном наборе `tools/cloud_eval/scenes.py`, обновив `fly_at_base` под текущий `CLOUDS_SCALE`).
3. **Кастомные типы облаков (после утверждения базовых 7 пресетов и освещения):**
   - **Cloud Streets (`A3`):** усиленные параллельные облачные улицы вдоль ветра с чистыми коридорами неба в ветреные дни.
   - **Stratocumulus undulatus (`B2`/`B3`):** выраженная поперечная волновая модуляция валов поверх `profile_stratocumulus`.
   - При желании пользователя — расширение гроз (`D3` слоистый шкваловый ворот / `D6` мамматусы на нижней стороне наковальни).

### Следующий этап — Шаг 2.5: Замер GPU мс в живом Minecraft и согласование масштаба
*(Выполнить после приёмки Шага 3.2!)*
1. **Замерить реальный бюджет GPU (`viewfinder` → `profile_frames` с замороженными тиками)** в сценах день / закат / дождь / гроза / ночь:
   - Целевой бюджет всей облачной подсистемы — **≤ 4.0 мс** на RX 6800 XT.
   - Особо проверить цену `16` лучей в coarse `cloud_scatter.csh` + `12–16` в fine + `tricubic` `colortex7` (до `24 км`) + `P2.5d` + `F1 Fractus`.
   - Если вылезет за `4.0 мс` — оптимизировать по убыванию цены без потери качества: (1) сузить `tricubic` `colortex7` до `< 8–10 км` или перевести на аппаратный trilinear; (2) `P2.5d` без доп. 3D-чтения `d_up`; (3) сократить `F1 Fractus` до 1–2 upwind-сэмплов `< 10 км`; (4) вернуть `fine` passes `10..11` к `8` лучам (сохранив `16` в coarse и `16` в финальном pass 12).
2. **Согласовать с пользователем `CLOUDS_SCALE` и `CLOUDS_VOLUMETRIC_ALTITUDE`:** оставить реалистичные `1.0 / 1500.0` или вернуть `10.0 / 1800.0`.

### Финальный этап — Шаг 4: Удаление временного LES, чистка меню/профилей и полная валидация
*(Запускать ТОЛЬКО после приёмки Шага 3 и 2.5!)*
1. **Удалить временный LES:** убрать `#ifdef CLOUDS_PHASE1_LES` из `density.glsl` / `troposphere.glsl`, убрать `customTexture.les_water_tex` из `shaders/shaders.properties` и удалить `rm shaders/image/tmp_les_1440.dat`.
2. **Синхронно почистить меню и профили** (`shaders/settings.glsl` — читать только через `grep`!, `shaders/shaders.properties`, `shaders/lang/en_US.lang`):
   - убрать мёртвую `CLOUDS_VOLUMETRIC_AMBIENT_STEPS` (единственный текущий фейл `properties_lint.py`!) и другие неиспользуемые опции, сохранив `#ifdef`-декои для булевых опций Iris;
   - проверить профили `Low` / `Medium` / `High` / `Ultra` / `Screenshot`.
3. **Полный прогон проверок:**
   - `bash tools/shadercheck/run_checks.sh` → `matrix.py` = **0 ошибок** (все измерения `world0`/`world-1`/`world1`, `TAA`/`TAAU`, `VL`, `DISTANT_HORIZONS`/`VOXY`), `properties_lint.py` = **OK**;
   - `Suite.verify()` → `drift = 0`;
   - живой Minecraft (`viewfinder`): `Iris reload` = **0 ошибок**, `find_nan_source` = **0 NaN/Inf**, `profile_frames` → **≤ 4.0 мс макс**;
   - финальный парный PNG-лист **`PT (Эталон)` | `Новый RT` | `Живой Minecraft`** + таблица GPU мс → финальный коммит после подтверждения пользователя.

---

## 4. Справка по ключевым файлам и командам
- **Локальные фото-референсы (`A1`–`F4`):** `docs/research/cloud-photo-references.md` и `docs/research/cloud_refs/`
- **Локальный архив Guerrilla HZD / Nubis³ / Takram:** `/home/ultra119/photon-cloud-archive.V0zqjxUl/cloud_refs/`
  - Guerrilla HZD/N17 NDF & shaper: `repos/clouds/packages/runtime/src/procedural/hzd/{ndf.wgsl.ts,shaper.wgsl.ts,noise.wgsl.ts}` + `generate/profile-tables.ts` + `procedural/weather/states.ts` + `examples/lab/hzd/bench/views.ts` (`LAYOUT_PRESETS.scattered`, `STORM_PRESET`)
  - Nubis³ noise sampler: `repos/clouds/assets/nubis-voxel-clouds/Code Fragments/VoxelCloudSampler.cg`
- **Канонические сцены и офлайн-стенд:** `tools/cloud_eval/scenes.py`, `tools/offline/clouds.py` (`Suite(r, use_scatter=True)`), `tools/offline/clouds_pt.comp`
- **Последние контрольные листы этой сессии (`tools/cloud_eval/les/scratch/`):**
  - `hzd_presets_day_7x2_v2.png` (7 пресетов днём с длинными грядами по стоку)
  - `hzd_presets_sunset_night.png` (закат и ночь)
  - `pt_vs_rt_lighting_v2.png` (256 SPP PT vs RT по 8 сценам)
  - `pt_vs_rt_vs_live_v2.png` (3-сторонний лист `PT | RT | Живой Minecraft`)
- **Окружение:**
```bash
export PHOTON_GPU=1 SHADER_ROOT="$PWD/shaders" NO_INJECT=shadowtex0
PY="${PHOTON_PYTHON:-$HOME/.cache/photon-offline/bin/python}"
python3 tools/shadercheck/check.py /world0/deferred1.fsh frag
python3 tools/shadercheck/properties_lint.py
```
