# Handoff & План развития объёмных облаков Photon (актуально на 25.12.2026)

> **Старт для нового агента:** Прочитай этот документ целиком + `.agents/skills/photon-pt/SKILL.md`, затем проверь `git status --short` и `git log -2`.
> **Текущий стабильный чекпоинт:** ветка `copy-arena`, коммит с портом **Guerrilla HZD / N17 + Nubis Evolved LUT + `NubisVoxelCloudNoise` (`b22b8fe`) + фиксом шипов на крыше облаков** (поверх `b22b8fe`).
> **Внимание по масштабу/высоте (временный тест!):** в `shaders/settings.glsl` сейчас выставлены реалистичные тестовые `CLOUDS_SCALE = 1.0` и `CLOUDS_VOLUMETRIC_ALTITUDE = 1500.0` (раньше было `10.0` и `1800.0`) по просьбе пользователя — позже согласовать, оставить или вернуть.

---

## 1. Жёсткие правила пользователя (соблюдать БЕЗ ИСКЛЮЧЕНИЙ)

1. **СКРИНЫ НЕ АНАЛИЗИРОВАТЬ САМОМУ И НЕ ПРОВЕРЯТЬ ЦИФРЫ ПО СКРИНАМ!** При пулле любых скриншотов (из `viewfinder` или офлайн-рендеров) **НЕ открывать их `read_file`, НЕ оценивать визуал словами, НЕ снимать метрики с PNG-скринов** — просто сохранить в `tools/cloud_eval/les/scratch/` + оформить артефакт и отдать напрямую пользователю на просмотр.
   - Для собственной диагностики используй **только** `check.py`, `Suite.verify()`, 3D-аудит геометрии/плотности (`sample_geometry_grid`), `find_nan_source`, `profile_frames` и линейные HDR-буферы PT vs RT.
2. **Старый `shaders/include/sky/clouds/troposphere.glsl` НЕ читать** (не лезть в `git show` до Фазы 1).
3. **Поверхность, края и физику света из коммита `b22b8fe` (v3) НЕ ЛОМАТЬ!** Пользователь подтвердил: детали/края текущего шейдера нравятся.
   - **Сохраняем нетронутыми:**
     - Двухкаскадный физический солвер `cloud_scatter.csh` + `scatter_clipmap.glsl` (`128×128×28` fine `8×8 км` + `64×64×16` coarse `28×28 км` в `bufferObject.5` SSBO + аналитический горизонт >13.4 км) и транспорт в `troposphere.glsl`.
     - Официальный 128³ шум `shaders/image/cloud_shape.dat` (`colortex6`, `NubisVoxelCloudNoise`: `R/G` Curly-Alligator, `B/A` Alligator) — используется для `GP7/b22b8fe` `ValueErosion` поверхности и `F1 Fractus`.
     - **UCLA-LES адиабатическую кривую плотности** (`lwc = d * (0.38 + 0.62 * d) * adiabatic`, `extinction ≈ 0.115` — **НИКАКОГО** `pow(d, 0.45)`!).
     - Базовая 3D-текстура формы теперь запечена в `shaders/image/cloud_detail.dat` (`colortex7`, `128³ RGBA8`, `2×2×2` SS): точный Guerrilla HZD Perlin-Worley (`R`: `mean=0.503, std=0.104`) + 3 октавы Worley fBm (`G/B/A`: `mean≈0.695, std≈0.103`).
     - Таблицы профилей `Nubis Evolved` запечены в `shaders/image/cloud_profile_lut.dat` (`customTexture.cloud_profile_lut`, `64×64 RGBA8`, `16 КБ`, `0` новых слотов `image.*`).
4. **Только Iris** (`CUSTOM_IMAGES`, `COMPUTE_SHADERS`, `SSBO`). Лимит `image.*` — **строго ≤ 16** (сейчас `14/16` в норме, `15/16` с `GI_DEBUG`).
5. **Целевой бюджет GPU:** **≤ 4.0 мс макс** на RX 6800 XT суммарно на всю облачную подсистему (текущий `cloud_scatter.csh` 13 проходов = `1.82 мс`).
6. **Границы правок:**
   - **НЕ трогать:** игровую автоэкспозицию, баланс белого, тонмаппер; верхние слои (`altocumulus.glsl`, `cirrus.glsl`, `noctilucent.glsl`) — оставлять совместимыми.
   - **Временный `#define CLOUDS_PHASE1_LES`** и `shaders/image/tmp_les_1440.dat` (`customTexture.les_water_tex`) удалить только в самом конце (Шаг 4).
   - **Не трогать** `.gitignore` и `docs/research/cloud_refs/`. Новые коммиты делать только после приёмки / по запросу пользователя.

---

## 2. Что уже сделано и принято в текущем чекпоинте

### Готовая архитектура (Guerrilla HZD / N17 + Nubis Evolved LUT + `b22b8fe` `Nubis³`)
1. **Офлайн-стенд с реальным `cloud_scatter.csh`:** [tools/offline/clouds.py](../../offline/clouds.py) (`Suite(r, use_scatter=True)`), привязаны `colortex6` (`NubisVoxelCloudNoise`), `colortex7` (`HZD Perlin-Worley`), `cloud_profile_lut` (`64×64 RGBA8`), `bufferObject.5` SSBO.
2. **Карта погоды Guerrilla `N17` + пространственные ячейки стилей `12–25 км`:** [coverage_map.glsl](../../../shaders/include/sky/clouds/coverage_map.glsl)
   - 4-октавный Perlin, дилатированный 2-октавным Worley («острова с соединительной тканью») × синоптический гейт (**0 аналитических эллипсов** — полностью убрало «НЛО» и «частые пупляхи»).
   - В `colortex8.zw` (`512×512 RGBA16`, 4 уровня клипмапа `±127 км`) хранятся `(coverage, topType)` с 16-битным bilinear-фильтром; `(bottomType, minHeight, maxHeight)` вычисляются в `sample_cloud_ndf()` из `topType` + гладкого `cf_perlin2` (`~14 км` длина волны; **НЕ** `noisetex`, т.к. `noise.png` — белый шум!).
   - В ясный день по ячейкам `12–25 км` одновременно сосуществуют `broken Stratocumulus`, `Humilis`, `Mediocris` и башни `Congestus`, а глобальная погода/`worldDay` плавно сдвигает `bias`.
3. **3D-шейпер HZD «в лоб» + сохранённая поверхность `b22b8fe`:** [density.glsl](../../../shaders/include/sky/clouds/density.glsl)
   - Tricubic B-spline чтение `colortex7` (`5.2 км` тайл, до `24 км`) + `cloud_profile_lut` (`Nubis Evolved` `top/bottom/peak`, ручной 4-tap `texelFetch` bilinear, т.к. Iris привязывает сырые `.dat` `customTexture` как `GL_NEAREST`) + `H7 baseLump` (живое 3D-дно из `A.g` Worley без плоского среза и без НЛО-линзы) + `H6` гладкий `hzd_column_top` + `H5 Horizon Ring` (`18–48 км`) + `P2.5d Edge Character` + `F1` multi-tap `Fractus`.
   - **Фиксы шипов на крыше и горизонтальных полос:**
     1. Убрано чтение белого шума `noisetex` (`94 м`/тексель!) для `max_h`/`min_h`/`bottom_type`/`jit` → заменено на гладкий C2 `cf_perlin2` (`30m int_spike p99` упал до `0.021` = 1 Z-шаг!).
     2. Убраны экспериментальные `hzd_flank_delta` и `hzd_turrets`, добавлен `top_taper = smoothstep(1.0, 0.92, h)`.
     3. В [troposphere.glsl](../../../shaders/include/sky/clouds/troposphere.glsl) возвращён **`sample_coarse_ssbo_trilinear`** (вместо однослайсового `sample_coarse_ssbo_bilinear`, который давал 16 горизонтальных полос на облаках в зоне `4–13.5 км`) + ручной 4-tap bilinear на `cloud_profile_lut` (убрал `GL_NEAREST`-ступеньки в Iris).
   - **Поверхность и физика `b22b8fe`:** порядок `GP7` — поверх HZD-профиля `P` работает `colortex6` `NubisVoxelCloudNoise` `ValueErosion` (с мягкой модуляцией `P2.5d`), ближний HHF fold (`< 220 м`), адиабатическая кривая UCLA-LES и `cloud_scatter.csh`.
4. **Статус проверок перед коммитом:**
   - `check.py`: `prepare.fsh`, `prepare1.fsh`, `prepare1_a.csh`, `deferred.fsh`, `deferred1.fsh` (Overworld + Nether + End) — **0 ошибок**;
   - `Suite.verify()`: **`max_drift = 0`, `max_cache_drift = 0.0`**;
   - Линейные HDR-буферы контрольных рендеров (`tools/cloud_eval/les/scratch/hzd_n1_nospike_A1_A2_A4.png`): **0 NaN / Inf**;
   - 3D-аудит (`24×24 км`): `A1 cov3D=17.3%`, `A2_mixed cov3D=30.7% (zb=0.07/0.16/0.30, zt=0.45/0.57/0.76)`, `A4 cov3D=38.1%`, `E1_rain cov3D=97.1%`, `D1_thunder cov3D=97.5%`, `clip=0.0%` везде.

### История неудачных тупиков (НЕ ПОВТОРЯТЬ!)
- **v1:** плоский 2.5D блин + `385 м` тайл + `pow(d, 0.45)` → полосы-обои и плоский серый потолок.
- **v2 / Шаг 2 v1–v2 / `pmndrs/clouds` `P9-B/C`:** дискретные аналитические 2D-эллипсы (`cellDome` / `cf_massif_layer`) + большой `edge_lift` (`280 м`) + `head_bulge` → мультяшные «пупляхи», линзовидные «НЛО» и «грибы». **Никаких 2D-эллипсов!**
- **Экспериментальные `P2.6b flankBulge` и `P2.3c hzdTurrets` поверх `hzd_column_top`:** давали острые шипы на крыше облаков (выключены и убраны, как в Guerrilla `N1` default).

---

## 3. Что делать дальше (для следующего агента)

### Ближайший этап — Шаг 2.5: Проверка фикса шипов, замер GPU мс и полировка шероховатостей дневного Cumulus
1. **Показать/проверить фикс шипов и собрать фидбек по «шероховатостям»:** контрольный лист уже лежит в `tools/cloud_eval/les/scratch/hzd_n1_nospike_A1_A2_A4.png` (плюс при необходимости отрендерить панораму 360° после фикса).
2. **Замерить реальный бюджет GPU в живом Minecraft (`viewfinder` → `profile_frames` с замороженными тиками):**
   - Целевой бюджет всей облачной подсистемы — **≤ 4.0 мс** на RX 6800 XT.
   - Сейчас `density.glsl` портирован «в лоб» (tricubic `8-tap` на `colortex7` до `24 км`, `P2.5d` с доп. 3D-чтением `h_m + 80 m`, 3-tap `F1 Fractus`).
   - **Если `profile_frames` вылезет за `4.0 мс`** — оптимизировать по порядку убывания цены (сохраняя визуал):
     1. сузить дальность tricubic `colortex7` (например, `< 8–10 км` или перевести на аппаратный trilinear, так как `colortex6` `Nubis³` на `460 м` скрывает фасетки);
     2. перевести `P2.5d` с 3D `d_up` на высоту `h` + 2D-градиент покрытия в `colortex8` (`0` доп. 3D-фетчей);
     3. сократить `F1 Fractus` до 1–2 upwind-сэмплов и дальности `< 10 км`;
     4. при необходимости добавить `PF1` 2D bounds-ускоритель пустого пространства.
3. **Согласовать с пользователем `CLOUDS_SCALE` и `CLOUDS_VOLUMETRIC_ALTITUDE`:** оставить реалистичные `1.0 / 1500.0` или вернуть игровые `10.0 / 1800.0` (либо привязать к опциям).

### Следующий этап — Шаг 3: Разные типы/морфологии облаков + пространственный и дневной блендинг + PT-валидация
*(После подтверждения дневного Cumulus и бюджета ≤ 4 мс!)*

> **Почему сейчас при скипе дней небо выглядит почти одинаково:** сейчас в ясную погоду `coverage_map.glsl` и `density.glsl` используют **одну и ту же изотропную морфологию** (N17 Perlin-Worley + один и тот же `shapeTile = 5.2 км`), меняя лишь высоту/покрытие (`topType` / `cov`), а `streets`/`stratocumulus` почти не меняют саму геометрию гряд и почти не выпадают по дням.

1. **Реализовать полноценную систему разных типов облаков и плавного блендинга между ними (без новых 3D-текстур и слотов `image.*` — на базе текущих `colortex7` + `colortex6` + `cloud_profile_lut`):**
   - **Двухуровневое смешивание (пространственные ячейки `12–25 км` + дневная/погодная смена):**
     - В мире вычисляется плавное 2D-поле **региональных весов морфологии** (`cf_perlin2` с длиной волны `14–25 км`, смещаемое дневным/погодным `bias` по `worldDay`, влажности, ветру и `rainStrength`/`thunderStrength`), чтобы:
       1. в один и тот же день в разных секторах горизонта сосуществовали разные стили с плавными переходами (без швов и без дрейфа при движении камеры);
       2. при скипе дней (`worldDay`) заметно менялся доминирующий характер неба (а не один и тот же кумулус каждый день).
   - **Целевые различимые морфологии (плавно блендятся через координаты, гейт, LUT, `T` и масштаб шума):**
     - **Cumulus humilis (`A1`):** разреженные лёгкие «подушки» с более мелким масштабом ячеек, широкими просветами и малой высотой.
     - **Cumulus mediocris (`A2`):** классические развитые кучевые гряды и объёмные купола средней высоты.
     - **Cloud Streets (`A3`):** чёткие вытянутые вдоль ветра параллельные гряды с чистыми коридорами неба (анизотропное растяжение координат по `clouds_wind_dir` + поперечная волна гейта, сильнее в ветреные дни).
     - **Cumulus congestus (`A4`):** редкие гигантские башни (`2.4–3.2 км`) с широкими просветами, крупным масштабом массива и сильной конвективной «цветной капустой».
     - **Stratocumulus / Undulatus (`B1`, `B2`, `B3`, `C1`):** волнистые валы и ячеистый покров с разрывами (плоский верх LUT `topType ≈ 0.24`, мягкий низ `bottomType`, волновая модуляция вдоль/поперёк ветра — эффектно на закате и сверху).
     - **Rain / Nimbostratus (`E1`, `C3`):** плотный связный дождевой покров с живым волнистым дном + усиленный `F1 Fractus/scud` (без плоского потолка и без «дырок-прожекторов»).
     - **Thunderstorm / Cumulonimbus + Anvil (`D1`–`D6`):** сохранить сильную текущую грозу, довести нависающую волокнистую наковальню (`Curly-Alligator`), при желании добавить редкие шкваловый ворот (`D3`) / мамматусы (`D6`) параметрической 3D-математикой поверх тех же текстур.
   - **Sunset & Night (`sunset`, `night`, `rain_horizon`):** проверка баланса освещения, серебряного края и лунного света.
2. Обновить `tools/offline/clouds_pt.comp` (проверить совместимость с `cloud_profile_lut` и `colortex7`!) и прогнать **PT vs Новый RT** по линейным HDR-буферам на полном наборе `tools/cloud_eval/scenes.py` (обновить `fly_at_base` под текущий `CLOUDS_SCALE` или вычислять динамически из stage 8). Цель: линейная ошибка `Y ≤ 4–5%`, без тайлинга и 1 spp точек. Показать PNG-лист пользователю без собственного анализа.

### Финальный этап — Шаг 4: Удаление временного LES, чистка меню/профилей и полная валидация
*(Запускать ТОЛЬКО после приёмки Шага 3!)*
1. **Удалить временный LES:** убрать `#ifdef CLOUDS_PHASE1_LES` из `density.glsl` / `troposphere.glsl`, убрать `customTexture.les_water_tex` из `shaders/shaders.properties` и удалить `rm shaders/image/tmp_les_1440.dat`.
2. **Синхронно почистить меню и профили** (`shaders/settings.glsl` — читать только через `grep`!, `shaders/shaders.properties`, `shaders/lang/en_US.lang`):
   - убрать мёртвую `CLOUDS_VOLUMETRIC_AMBIENT_STEPS` (единственный текущий фейл `properties_lint.py`!) и другие неиспользуемые опции, сохранив `#ifdef`-декои для булевых опций Iris;
   - проверить профили `Low` / `Medium` / `High` / `Ultra` / `Screenshot`.
3. **Полный прогон проверок:**
   - `bash tools/shadercheck/run_checks.sh` → `matrix.py` = **0 ошибок** (все измерения `world0`/`world-1`/`world1`, `TAA`/`TAAU`, `VL`, `DISTANT_HORIZONS`/`VOXY`), `properties_lint.py` = **OK**;
   - `Suite.verify()` → `drift = 0`;
   - живой Minecraft (`viewfinder`): `Iris reload` = **0 ошибок**, `find_nan_source` = **0 NaN/Inf**, `profile_frames` (день, закат, дождь, гроза, ночь) → **≤ 4.0 мс макс** на всю облачную подсистему;
   - финальный парный PNG-лист **`PT (Эталон)` | `Новый RT` | `Живой Minecraft`** + таблица GPU мс → финальный коммит после подтверждения пользователя.

---

## 4. Справка по ключевым файлам и командам
- **Локальные фото-референсы (`A1`–`F4`):** `docs/research/cloud-photo-references.md` и `docs/research/cloud_refs/`
- **Локальный архив Guerrilla HZD / Nubis³ / Takram:** `/home/ultra119/photon-cloud-archive.V0zqjxUl/cloud_refs/`
  - Guerrilla HZD/N17 NDF & shaper (выбранная база!): `repos/clouds/packages/runtime/src/procedural/hzd/{ndf.wgsl.ts,shaper.wgsl.ts,noise.wgsl.ts}` + `generate/profile-tables.ts` + `procedural/weather/states.ts`
  - Takram (`X3`): `repos/clouds/packages/runtime/src/procedural/density.wgsl.ts` (`PROC_TAKRAM_WGSL`)
  - Nubis³ noise sampler: `repos/clouds/assets/nubis-voxel-clouds/Code Fragments/VoxelCloudSampler.cg`
- **Канонические сцены:** `tools/cloud_eval/scenes.py` (`clear_near`, `clear_mid`, `clear_horizon`, `sunset`, `rain_up`, `night`, `rain_horizon`, `fly_at_base`)
- **Офлайн-стенд с реальным `cloud_scatter.csh`:** `tools/offline/clouds.py` (`Suite(r, use_scatter=True)`)
- **Окружение:**
```bash
export PHOTON_GPU=1 SHADER_ROOT="$PWD/shaders" NO_INJECT=shadowtex0
PY="${PHOTON_PYTHON:-$HOME/.cache/photon-offline/bin/python}"
python3 tools/shadercheck/check.py /world0/deferred1.fsh frag
python3 tools/shadercheck/properties_lint.py
```
