# План стабилизации освещения внутри PT и совпадения с вне-PT областями

Только диагностика и план — исходники не менялись. Цель: убрать видимый «шов» между зоной трассировки (`rtgi_world` внутри `RT_CLIPMAP_SIZE`) и областями вне неё (дальний террейн за клипмапом, Voxy/DH LoD, рука, вода/стекло/частицы), а также стабилизировать сам PT при смене погоды, времени суток и движении камеры.

---

## 1. Аудит реальных расхождений в коде

```mermaid
flowchart TB
    subgraph InPT["Внутри PT (rtgi_world)"]
        P1["colortex4 per-direction<br/>(облака + закат + озон)"]
        P2["voxel_light_color_table<br/>× EMISSION_STRENGTH"]
        P3["Реальный albedo bounce<br/>(multi-bounce + world_cache)"]
        P4["shadowtex + voxel DDA<br/>+ RT contact AO"]
    end

    subgraph OutPT["Вне PT (border / LoD / hand / translucents)"]
        O1["Скаляр sky_up (нет L1 направления)<br/>+ copy-paste night_sky в 3 местах"]
        O2["Один персиковый blocklight_color<br/>(игнорирует EMISSION_STRENGTH)"]
        O3["Жёсткий серый ground_bounce = 0.18"]
        O4["Разные ветки D4 vs forward:<br/>RTGI_INTENSITY, NO_SHADOW_MAP,<br/>End 0.1x, ao=1.0, foliage_sky_fill"]
    end

    InPT -. "видимый шов<br/>на границе fade_xz=12,<br/>Voxy, стекле и руке" .- OutPT
```

### Конкретные разрывы по файлам

| # | Узел | Внутри PT | Вне PT | Эффект |
|---|---|---|---|---|
| 1 | **Направленность неба** | `voxel_environment()` в [path_trace.glsl](../../shaders/include/lighting/rt/path_trace.glsl#L69-L94) семплирует `colortex4` по направлению луча | `rtgi_fallback_radiance()` в [diffuse_lighting.glsl](../../shaders/include/lighting/diffuse_lighting.glsl#L100-L127) использует один скаляр `sky_up` + искусственное затемнение `shadow_side_dim` | На закате/рассвете стены к солнцу и от солнца резко меняют тон на границе клипмапа и Voxy |
| 2 | **Отскок от земли** | Реальный цвет/яркость блоков в вокселях (`world_cache` + отскоки) | Фиксированный серый `ground_bounce = 0.18 * (...)` в [diffuse_lighting.glsl](../../shaders/include/lighting/diffuse_lighting.glsl#L110-L115) | В снежных биомах и пустыне низ скал и листвы темнее/холоднее за клипмапом; в тёмном лесу/базальте — светлее |
| 3 | **Blocklight / эмиттеры** | Цветная палитра `voxel_light_color_table` × `EMISSION_STRENGTH` ([voxel_palette.glsl](../../shaders/include/lighting/voxel/voxel_palette.glsl#L26-L40)) | Один персиковый `blocklight_color` × `blocklight_scale = 6.0`, **без `EMISSION_STRENGTH`** ([diffuse_lighting.glsl](../../shaders/include/lighting/diffuse_lighting.glsl#L96-L98)) | Слайдер `EMISSION_STRENGTH` меняет свет только внутри PT; цветные лампы (души, редстоун, морской фонарь) за границей скачком превращаются в оранжевый |
| 4 | **D4 vs forward translucents** | `PROGRAM_DEFERRED4` умножает на `RTGI_INTENSITY` и использует `sky_fallback_color` + `ground_bounce` | `!PROGRAM_DEFERRED4` (`gbuffers_all_translucent`, `voxy_translucent`, `dh_water`) **не** умножает на `RTGI_INTENSITY`, теряет `ground_bounce`, имеет другую форму `up_factor` и **`0.1 * ambient_color`** в Энде против `sky_fallback_color` в D4 ([diffuse_lighting.glsl](../../shaders/include/lighting/diffuse_lighting.glsl#L123-L140)) | Вода, лёд, витражи, Voxy-вода и дальний террейн в Энде расходятся по яркости и контрасту с сушей |
| 5 | **Прямой свет Voxy translucent** | `lift(max0(NoL), 0.25) * shadows` | [voxy_translucent.glsl](../../shaders/program/voxy_translucent.glsl) задаёт `#define NO_SHADOW_MAP` и уходит в ветку [diffuse_lighting.glsl](../../shaders/include/lighting/diffuse_lighting.glsl#L346-L360) (`lift(..., 0.5) * 0.6 + 0.4` × `ao * pow4(sl)`) | Совершенно другая кривая терминатора и явные стыки на воде/стекле между ваниллой и Voxy |
| 6 | **Рука (`rtgi_hand`)** | В комнате/пещере у стены учитываются отскоки, цвет эмиттера и закрытое небо | `if (kind != rtgi_world) return fallback;` ([diffuse_lighting.glsl](../../shaders/include/lighting/diffuse_lighting.glsl#L177)) | Предмет в руке всегда «плоско» освещён уличным `fallback` + персиковым blocklight, даже стоя рядом с синим фонарём или внутри тёмного дома |
| 7 | **AO и листва** | `sample_rt_ao()` даёт `< 1.0`, плюс `foliage_sky_fill` умножается на `ao` ([diffuse_lighting.glsl](../../shaders/include/lighting/diffuse_lighting.glsl#L378-L388)) | Вне `rtgi_world` `sample_rt_ao()` всегда возвращает `1.0` ([d4_deferred_shading.fsh](../../shaders/program/d4_deferred_shading.fsh#L186-L188)); forward-вызовы вообще без `foliage_sky_fill` | Далёкие леса/LoD и `CAVE_LIGHTING_I`/`nightVision` немного светлее и площе ближних |
| 8 | **Дублирование интеграла неба и ночного сдвига** | `path_trace.glsl:83-90` применяет `night_sky = mix(avg, luma, 0.30) * 0.72` | Тот же блок скопирован в [d0_sky_map.fsh](../../shaders/program/d0_sky_map.fsh#L238-L267) и **повторно** считается 32-сэмпловым циклом в [d4_deferred_shading.vsh](../../shaders/program/d4_deferred_shading.vsh#L100-L124) (на 1 кадр новее, чем `(191, 2)`) | Риск рассинхрона и лишняя работа в вершинном шейдере |
| 9 | **Внутри-PT нестабильность** | `path_trace.glsl` берёт `cloud_vis` через `colortex8` и сэмплирует `colortex4` обычным `sample_cosine_hemisphere`; `clamp_bounce_radiance()` ограничивает отскоки по `RTGI_MAX_RADIANCE` (`× 2.5` при `AUTO_EXPOSURE`) | — | При переменной облачности и 4× физическом солнце появляются мерцание просветов в небе и лёгкий дрейф контраста на границе `world_cache` / `fade_xz` |

*(Справка по свободным слотам `colortex4` столбец `191`: заняты `0` `light_color`, `1` `ambient_color`, `2` интеграл купола, `3` `overcast_horizon_mist`, `4..6` `sky_clock_row`, `101` `air_fog_ambient_color`. Строки **`7..100` свободны**.)*

---

## 2. Поэтапный план

### Этап 0 — Контрольные измерения шва (Viewfinder)
Перед правками зафиксировать 4 воспроизводимые точки с `control_ticks freeze` и одинаковым `frameCounter`:
1. **Граница клипмапа / Voxy на ясный закат:** склон, пересекающий `RT_CLIPMAP_SIZE / 2` (лицевая сторона к солнцу и тыльная к небу). Измерить линейную яркость и цветность по обе стороны `fade_xz` (12 блоков).
2. **Пасмурный закат (`rain = 1.0`):** проверить совпадение `rtgi_world` ↔ `LoD` ↔ вода (`gbuffers_all_translucent` / `voxy_translucent`).
3. **Энтер/Незер/Энд (особенно Энд):** суша внутри PT vs дальний остров vs вода/портальное стекло.
4. **Интерьер / ночь с цветным светом и предметом в руке:** стена с факелом/фонарём душ vs рука vs граница клипмапа с `EMISSION_STRENGTH = 0.5 / 1.0 / 2.0`.

---

### Этап 1 — Единый источник небесного освещения (L1 SH из `colortex4`)
**Файлы:** [d0_sky_map.fsh](../../shaders/program/d0_sky_map.fsh), [d4_deferred_shading.vsh](../../shaders/program/d4_deferred_shading.vsh), [diffuse_lighting.glsl](../../shaders/include/lighting/diffuse_lighting.glsl), [sky/projection.glsl](../../shaders/include/sky/projection.glsl)

1. Вынести общую функцию калибровки ночного неба (`apply_night_sky_grade()`) в одно место (включаемую и `d0_sky_map.fsh`, и `path_trace.glsl`), чтобы исключить дрейф между 3 копиями.
2. В `d0_sky_map.fsh` один раз за кадр (вместо повторных 32 выборок в `d4_deferred_shading.vsh`) посчитать **L1 Spherical Harmonics** по верхней полусфере `colortex4` и записать 4 коэффициента в свободные строки `colortex4`:
   * `(191, 8)`: `sh_c0` (DC — средний цвет купола, совместимый по масштабу с `(191, 2)`)
   * `(191, 9..11)`: `sh_cx`, `sh_cy`, `sh_cz` (направленный градиент восток/запад, верх/низ, север/юг)
   *(Цена: та же одна петля 32 выборки, 0 дополнительных проходов, ~0.005 мс.)*
3. В `rtgi_fallback_radiance()` заменить скалярный `sky_up` + искусственный `shadow_side_dim` на **честную оценку L1 SH по нормали `flat_normal`** (с позитивным клампом / Geomerics-растяжкой, чтобы исключить уход в отрицательные значения на резком закате).
4. **Эффект:** стены за границей клипмапа и горы Voxy автоматически получают тёплый отсвет со стороны заката и холодный озоновый синий с противоположной стороны — как внутри PT.

---

### Этап 2 — Выровнять `rtgi_fallback_radiance()` между D4, forward, Voxy и измерениями
**Файлы:** [diffuse_lighting.glsl](../../shaders/include/lighting/diffuse_lighting.glsl), [voxy_translucent.glsl](../../shaders/program/voxy_translucent.glsl), [gbuffers_all_translucent.fsh](../../shaders/program/gbuffers_all_translucent.fsh), [dh_water.fsh](../../shaders/program/dh_water.fsh)

1. **Единая ветка `rtgi_fallback_radiance()`** для `PROGRAM_DEFERRED4` и forward-проходов:
   * Все Overworld-вызовы используют один и тот же L1 SH + `ground_bounce` + `sky_vis` + `SKYLIGHT_I` + `RTGI_INTENSITY`.
   * В **Энде** убрать расхождение `10×` (`0.1 * ambient_color` против `sky_fallback_color`) — оба пути читают единый `(191, 2)` / `sh_c0`.
   * В **Незере** оставить единый `ambient_color` из `(191, 1)` с тем же множителем.
2. **Привязать `block` fallback к `EMISSION_STRENGTH`:**
   * `block *= EMISSION_STRENGTH` в `rtgi_fallback_radiance()` — теперь слайдер яркости эмиттеров одинаково двигает свет внутри PT, на границе клипмапа, в руке и на полупрозрачных блоках.
3. **Уточнить `ground_bounce` вне PT:**
   * Заменить хардкодный `0.18` на оценку по локальному контексту (либо более мягкое смешивание с `sky_up`/альбедо текущего пикселя для вертикальных/нижних граней — без переусложнения: например, `mix(0.18, clamp(luma_bias, 0.08, 0.40), biome_snowy_or_arid)` либо просто откалибровать `0.18` по медиане `rtgi_world_cache` на Этапе 0).
4. **Сблизить `NO_SHADOW_MAP` в `voxy_translucent.glsl` с `d4_deferred_shading.fsh`:**
   * Убрать искусственный `+ 0.4` пол терминатора (`lift(max0(NoL), 0.5) * 0.6 + 0.4`) и заменить на согласованную кривую `lift(max0(NoL), 0.25) * shadows` + `sky_vis` (ведь косвенный свет неба уже даёт `rtgi_fallback_radiance()` — `+ 0.4` двойным счётом засвечивал теневую сторону Voxy-полупрозрачных объектов).
5. **Калибровка `sky_vis` и `fade_xz`:**
   * Расширить горизонтальный фейд на границе клипмапа с жёстких `min(12.0, ...)` до ~`16–24` блоков (если позволяет размер клипмапа `RT_CLIPMAP_SIZE`) и сравнить кривую `sky_vis = sl^3.5` с реальным PT под навесом/деревом на Этапе 0 — подогнать показатель степени или формулу `mix` под замер.
   * Выровнять затенение листвы (`foliage_sky_fill`) так, чтобы `ao` не создавал ступеньку на границе `rtgi_world` ↔ `rtgi_lod`.

---

### Этап 3 — Стабилизация руки (`rtgi_hand`)
**Файлы:** [diffuse_lighting.glsl](../../shaders/include/lighting/diffuse_lighting.glsl), [d4_deferred_shading.fsh](../../shaders/program/d4_deferred_shading.fsh)

Вместо чисто уличного `rtgi_fallback_radiance()` для предмета в руке:
* **Вариант A (рекомендуемый, дёшево):** читать **`rtgi_world_cache` напрямую** в позиции камеры/глаз (`world_cache_query_bilinear`) и смешивать с L1 SH небом × `eye_skylight` (если кэш пуст/старый — откат на `rtgi_fallback_radiance`). Рука мгновенно подхватывает **цветной свет** синего фонаря, красного редстоуна, лавы и тёплый отскок от стен комнаты!
* **Вариант B (проще, если кэш не подключён в D4):** передавать один 1×1 или 3×3 усреднённый зонд из `rtgi_filtered_img` / `rtgi_world_cache` в окрестности игрока.

*(Убедиться, что `d4_deferred_shading` остаётся ≤ 16 `image.*` и не раздувает VGPR — только чтение через `sampler` / лёгкий SSBO-read.)*

---

### Этап 4 — Стабилизация освещения ВНУТРИ PT
**Файлы:** [path_trace.glsl](../../shaders/include/lighting/rt/path_trace.glsl), [rtgi_temporal.csh](../../shaders/program/rtgi/rtgi_temporal.csh), [rtgi_world_cache_resolve.csh](../../shaders/program/rtgi/rtgi_world_cache_resolve.csh)

1. **Согласованность `clamp_bounce_radiance()` с экспозицией:**
   * Сейчас при `AUTO_EXPOSURE != AUTO_EXPOSURE_OFF` стоит `RTGI_MAX_RADIANCE * 2.5`. Проверить на ярком полдне и закате (4× физическое солнце), не обрезает ли `bounce == 0` (`0.25 * max_rad`) законный первый отскок от белого снега/кварца (если режет — интерьер становится темнее за клипмапом и при повороте камеры меняется яркость).
2. **Согласованность `world_cache` и primary trace при движении:**
   * Убедиться, что в `rtgi_world_cache_resolve.csh` и `path_trace.glsl` используется та же ночная калибровка и те же веса `cloud_vis` / `light_color` (чтобы кэш при смене погоды/заката не держал старый цвет неба дольше нужного).
   * На самом краю клипмапа (`edge < fade_xz`), где `world_cache` недополучает геометрию с внешней стороны, плавный переход в L1 SH из Этапа 1–2 скроет недоосвещённость.
3. **Снижение мерцания просветов в небе (только если Этап 0 покажет шум):**
   * Простой importance sampling по `colortex4` (либо лёгкое пространственное предсглаживание только для *диффузных* `voxel_environment()` лучей на `b >= 1`, не трогая резкость отражений!). Это уберёт «кипение» GI в переменную облачность без тяжелого 2D CDF.

---

### Этап 5 — Верификация и критерии приёмки

| Критерий | Как проверяем | Целевое значение |
|---|---|---|
| **Шов на границе клипмапа** | Линейная яркость/цветность на обеих сторонах `fade_xz` (полдень, закат, пасмурность) | Разница по яркости `< 10–15%` на ровной поверхности, плавный градиент без резкой ступеньки по тону |
| **Закат: стена к солнцу vs от солнца** | Voxy-скала/равнина за `RT_CLIPMAP_SIZE/2` | Тёплая сторона и холодная сторона сохраняют направление света за границей PT |
| **Рука в помещении с цветным светом** | Синий фонарь душ / лава / тёмная пещера | Предмет в руке принимает цвет и темноту комнаты вместо плоского уличного fallback |
| **Слайдер `EMISSION_STRENGTH`** | `0.5` vs `1.0` vs `2.0` на границе клипмапа и стекле | Согласованный сдвиг яркости внутри PT, на границе и в forward-проходах |
| **Энд / Незер / `voxy_translucent`** | Сравнение суши, LoD и воды | Нет 10× скачка в Энде; у Voxy-воды/стекла нормальная теневая сторона без двойного `+0.4` |
| **Сборка и бюджет** | `world0`, `world-1`, `world1`, `VOXY`, `DISTANT_HORIZONS`, `AUTO_EXPOSURE` on/off, `RTGI_WORLD_CACHE` on/off | 0 ошибок компиляции, `image_budget.py` ≤ 16, `profile_frames` без заметной регрессии (≤ 0.1–0.15 мс) |

---

## 3. Автоматизированное тестирование (без ручной подготовки сцен)

Вручную строить сцены и летать к границе клипмапа **не нужно**. В репозитории уже есть вся база, чтобы агент полностью автоматизировал проверки на 3 уровнях:

1. **Офлайн-контракт в `tools/offline/` (без запуска Minecraft):**
   * Добавить сьют `lighting_parity` рядом с `clouds` в [tools/offline/\_\_main\_\_.py](../../tools/offline/__main__.py#L18) (`SUITES = ("clouds", "lighting_parity")`) на базе существующего EGL-раннера (`docs/testing/offline.md`).
   * В одном compute-шейдере, который подключает **реальные** `d0_sky_map` L1 SH / `rtgi_fallback_radiance()` / `voxel_environment()`, прогнать синтетические сценарии (ясный полдень, закат, пасмурный закат, ночь, Энд, `EMISSION_STRENGTH = 0.5/1.0/2.0`, 6 нормалей куба ±X/±Y/±Z) и сравнить численную ошибку между `PT` (интеграл по направлениям купола) и `fallback` (L1 SH) — с жёстким выходом `exit != 0` при регрессии.
   * Плюсы: работает за секунды, детерминирован, не требует игры и ручных сцен.

2. **Автоматический live-прогон через Viewfinder MCP (в одиночном мире):**
   * Расширить или добавить скрипт по образцу [tools/viewfinder_benchmark.py](../../tools/viewfinder_benchmark.py) (`http://127.0.0.1:7150/mcp`), используя уже существующие MCP-инструменты:
     * `control_ticks(freeze)` + `set_scene(time, weather, x, y, z, yaw, pitch)` через `run_actions` (атомарная настройка без ручных команд и полётов!).
     * `set_shader_options` для A/B-переключения `EMISSION_STRENGTH` (`0.5 / 1.0 / 2.0`), `RT_CLIPMAP_SIZE` (сдвиг границы прямо под одну и ту же гору/равнину без поиска места на карте!), `CLOUD_SHADOWS`, `RTGI_WORLD_CACHE`.
     * `inspect_texture` / `capture_frame` для снятия линейных RGB-значений `colortex4(191, 0..11)`, `colortex5` и `rtgi_filtered_img` в одних и тех же экранных координатах до и после правок, с автоматическим расчётом Δ яркости и цветности.
   * **Лайфхак для границы клипмапа:** вместо того чтобы вручную искать склон ровно в 128 блоках, скрипт просто меняет `RT_CLIPMAP_SIZE` (например, `128` ↔ `256` или `256` ↔ `384`) на **неподвижной** камере — одна и та же точка террейна/Voxy становится то внутри PT, то на границе, то полностью снаружи! Это даёт идеальный пиксель-в-пиксель A/B без малейшей геометрии или ручного строительства.

3. **Быстрый CPU-тест в `tools/shadercheck/`:**
   * Добавить проверку контрактов (как `rt_boundary_test.py` / `pt_state_test.py`): наличие единого вызова `apply_night_sky_grade`, `EMISSION_STRENGTH` в `rtgi_fallback_radiance()`, отсутствие `0.1 * ambient_color` расхождения в Энде, совпадение зарезервированных строк `colortex4(191, *)`.

**От пользователя нужно минимум:** только оставить открытым одиночный мир (с включённым Viewfinder) — всё остальное (сцену, время, погоду, A/B-переключения, замеры, графики/скриншоты и откат настроек) агент прогонит сам одной командой.

---

## Открытые решения перед реализацией
1. **Рука (`rtgi_hand`):** пробуем сразу Вариант A (выборка `rtgi_world_cache` у камеры в `d4_deferred_shading.fsh`) или сначала простой вариант через L1 SH + `eye_skylight`?
2. **Ground bounce вне PT:** достаточно ли статической калибровки по медиане сцены или добавить лёгкую биомную/альбедо-коррекцию (снег/пустыня)?
3. **С чего стартуем автоматизацию:** сначала лёгкий скрипт live A/B через Viewfinder MCP + `RT_CLIPMAP_SIZE` (сразу на текущем мире) или сначала офлайн-сьют `lighting_parity` в `tools/offline/`?
