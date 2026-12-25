# Handoff & План переноса нового рендерера облаков в Minecraft (от 24.12.2026)

**Текущий статус:**
- **Офлайн-этап на UCLA-LES (`1440.r8`)** — **ЗАВЕРШЁН И ПРИНЯТ** (4 сцены, 8 стресс-тестов, 1.15 мс холодный / 0.15 мс аморт. пересчёт + 0.76/1.06 мс 1 spp проход, `glslang = 0`).
- **Фаза 0 (аудит смежных файлов)** — **ЗАВЕРШЕНА.**
- **Фаза 1 (Game-First интеграция в живой Minecraft на временном `1440.r8`)** — **ЗАВЕРШЕНА И ПРИНЯТА ПО ФИЗИКЕ** (`Iris reload = 0` ошибок, `NaN/Inf = 0` во всех 7 буферах, самый тяжёлый проход всего кадра `Shadow Terrain solid 1.30 мс`).
- **Следующий шаг после `/compact` или в новом чате:** начинать с **Фазы 2** (двухкаскадный клипмап бесконечного мира + геймплейный стресс-тест) и **Фазы 3** (новая чистая процедурная плотность и погода vs PT, с удалением временного `tmp_les_1440.dat`).

---

## 1. Жёсткие правила пользователя (соблюдать строго)

2. **Старый `shaders/include/sky/clouds/troposphere.glsl` НЕ читать** (уже снесён и переписан с нуля; не откатывать и не подсматривать в `git show` старую логику).
3. **Вычищать старые костыли и хаки в смежных файлах** — ничего лишнего не оставлять.
4. **Не верить своим «глазам» — всё проверять числами** (линейный Rec.2020 `Y`, RGB bias, `p10/p90`, `|Δα|`, `1 spp` std/`p99`, `NaN`/`Inf`, GPU мс). Когда нужна визуальная проверка/сравнение — **собирать PNG-лист в `tools/cloud_eval/les/scratch/` и отдавать пользователю через `ask_question`** (не новым сообщением).
5. **Всё хранить внутри репозитория** (`tools/cloud_eval/les/`, прогоны в `scratch/`), ничего вовне.
6. **Коммиты не создавать** до финальной приёмки. Не трогать предсуществующий `.gitignore` и индексированные `docs/research/cloud_refs/`.
7. **Границы правок:**
   - **В объёме:** тропосфера, перенос света (`cloud_scatter.csh`), `d1_clouds`, `d2_clouds_upscaling`, `cloud_shadows`, `d0_sky_map` (совместимость), новая процедурная плотность + погода, синхронная чистка меню/профилей.
   - **НЕ трогать:** игровую автоэкспозицию, баланс белого, тонмаппер; верхние слои (`altocumulus.glsl`, `cirrus.glsl`, `noctilucent.glsl`) — оставить совместимыми.
8. **Целевой бюджет в игре:** **≤ 4.0 мс макс** на RX 6800 XT суммарно на всю облачную подсистему.
9. **В начале нового чата:** прочитать `.agents/skills/photon-pt/SKILL.md` и проверить `git status --short` (ветка `copy-arena`, актуальный HEAD `53689c4` `update eval`; незакоммичены только правки Фаз 0–1 в `shaders/`).

### Быстрые команды окружения
```bash
export PHOTON_GPU=1 SHADER_ROOT="$PWD/shaders" NO_INJECT=shadowtex0
PY="${PHOTON_PYTHON:-$HOME/.cache/photon-offline/bin/python}"
# Последовательная компиляция шейдеров (НЕ параллелить!):
python3 tools/shadercheck/check.py /world0/deferred1.fsh frag
python3 tools/shadercheck/properties_lint.py
# Офлайн-оценка 4 сцен LES:
python3 -B tools/cloud_eval/les/eval_suite.py --dir tools/cloud_eval/les/scratch/optimized_4views
```

---

## 2. Что уже сделано и проверено (точное состояние рабочего дерева)

### Офлайн-база (`tools/cloud_eval/les/`)
- [scatter.comp](scatter.comp): двухсеточный brick-compacted солвер `64×64×16 → 128×128×28`, полный `beam` до 16 км, без подогнанного `beam_scale = 0.89`.
- [troposphere.glsl](troposphere.glsl): иерархический консервативный пропуск пустоты (`max_water`), 9-шаговый `cloud_sun_depth` со сглаженным дальним джиттером, физичная `sky_radiance` (`w = 0.32 + 0.68 * z`), закрытие хвоста `T < 0.025`.
- [render.py](render.py), [eval_suite.py](eval_suite.py): 4-сценовый стенд (`close`, `backlit`, `lowsun`, `overhead`) против чистых PT-эталонов `results/{reference,ref_backlit,ref_lowsun,ref_overhead}.npz`.
- [results/gpu_optimized.txt](results/gpu_optimized.txt): холодный пересчёт `1.145 мс` (`1.537 мс` на 100% overcast), 1 аморт. fine-итерация `0.152 мс`, проход `0.763 / 1.063 мс` (640×360 / 960×503). Средняя ошибка по 4 сценам: `Y_sol = 3.65%`, `Y_edg = 3.47%`, `1spp p99_bot = 1.5%` на `close` (было `11.6%`).

### Интеграция в игру — Фазы 0 и 1 (уже в `shaders/`, компилируется `check.py` и `Iris reload = 0`)
- **`shaders/include/sky/clouds/density.glsl` (НОВЫЙ):** единый источник истины для геометрии слоя и `sample_cloud_density` (сейчас временно `#define CLOUDS_PHASE1_LES` читает `les_water_tex` = `shaders/image/tmp_les_1440.dat`; **файл `tmp_les_1440.dat` лежит на диске и игнорируется Git — обязательно удалить `rm shaders/image/tmp_les_1440.dat` и убрать `customTexture.les_water_tex` при переходе к Фазе 3!**).
- **`shaders/include/sky/clouds/troposphere.glsl` (ПЕРЕПИСАН С НУЛЯ, ~260 строк):**
  - Точная 8-tap трилинейная выборка через `texelFetch` из упакованного `128×128×56` `cloud_light_a_sampler` (**критично:** Iris создаёт кастомные `image.*` с `GL_NEAREST`, обычная `textureLod` давала контурные кольца!).
  - Широкое 9-tap усреднение `colortex8` по полусфере земли в `cloud_ground_radiance` с плавным выходом до границы круга (`r2 < 0.85`) — убрало проекцию резких теней на основания облаков.
  - Поддержка ночи (`light = moon_dir` при `sun_dir.y < -0.04`) и слайдеров `CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H/Z` + `CLOUDS_VOLUMETRIC_LIGHTING_STEPS`.
- **`shaders/program/clouds/cloud_scatter.csh` (НОВЫЙ) + `shaders/world0/prepare_a.csh`..`prepare_m.csh` (13 тонких обёрток):**
  - Использует **всего 2 `image.*`** (`cloud_light_a_img`, `cloud_light_b_img` `128×128×56 rgba16f`: `z=0..27` field, `z=28..55` moments; 14/16 активных `image.*` в норме, 15/16 с `GI_DEBUG` — строго `≤ 16`).
  - `bufferObject.5 = 1100000` (SSBO ~1.05 МБ): хранит сохранённую грубую `64×64×16` сетку (`packHalf2x16`) для тёплого старта между кадрами.
  - Проходы: `prepare_a` (coarse init) → `prepare_b..i` (8 coarse итераций, pass 8 сохраняет в SSBO) → `prepare_j` (fine init + 8-tap trilinear seed от coarse) → `prepare_k..m` (3 fine итерации 8/8/16 лучей → итог в `cloud_light_a_sampler`).
- **Вычищенные костыли Фазы 0:**
  - `shaders/include/sky/clouds/common.glsl`: удалены ~15 мёртвых констант старого оптимизатора, удалён хак 62% серого обесцвечивания воздушной перспективы и костыль `min_altitude > 50` / `mu_lift` / `skim` в `clouds_aerial_perspective`.
  - `shaders/include/sky/clouds/sampling.glsl`: убран принудительный `moving_lod = 0.55..1.35` блюр при движении (оставлен мягкий `0.45 → 0.0` только на кадре дизокклюзии).
  - `shaders/program/d2_clouds_upscaling.fsh`: убран постоянный 3×3 блюр `0.65 * grazing` на низком солнце, снижены `early_blur` (`0.45/0.25`) и `turn_blur` (`0.15`).
  - `shaders/include/lighting/cloud_shadows.glsl`: переведён на `density.glsl` (`sample_cloud_density` + `troposphere_extinction`).
  - `shaders/program/d1_clouds.vsh` / `d1_clouds.fsh` / `d0_sky_map.fsh`: прокинуты `cloud_sky_radiance` и `cloud_light_a_sampler`.
- **Остаточная заметка по `properties_lint.py`:** сейчас падает ровно на 1 мёртвой опции `CLOUDS_VOLUMETRIC_AMBIENT_STEPS` (её синхронно вычистим на Фазе 4 в `settings.glsl`, `shaders.properties`, `en_US.lang`).

### Замер контраста в живом Minecraft на Фазе 1 (объяснение замечания пользователя)
Сравнили правое облако (`x=600..820, y=180..410`) на [scratch/phase1_minecraft_parity.png](scratch/phase1_minecraft_parity.png) и [scratch/phase1_minecraft.png](scratch/phase1_minecraft.png):
- **PT 32k (ACES 0.19):** `p95_lin = 0.546`, `p10_lin = 0.219` (`ratio = 0.402`), `top_sRGB = (0.792, 0.763, 0.721)`, `R/B = 1.099`, `sky_sRGB = (0.167, 0.280, 0.455)`
- **Offline RT (ACES 0.19):** `p95_lin = 0.540`, `p10_lin = 0.237` (`ratio = 0.439`), `top_sRGB = (0.788, 0.757, 0.712)`, `R/B = 1.108`, `sky_sRGB = (0.168, 0.281, 0.455)`
- **Live MC (Lottes + AutoExposure):** `p95_lin = 0.458`, `p10_lin = 0.234` (`ratio = 0.510`), `top_sRGB = (0.738, 0.712, 0.678)`, `R/B = 1.088`, `sky_sRGB = (0.300, 0.361, 0.477)`

**Вывод по цифрам:**
- Цвет самой облачной физики (`R/B = 1.088` против `1.099` в PT) **совпал практически 1-в-1** — облако не ушло в синеву/желтизну по физике.
- Более тусклая белая шапка (`p95_lin 0.458` vs `0.546`) и сниженный визуальный контраст (`ratio 0.510` vs `0.402`) вызваны **исключительно игровой постобработкой + верхними слоями:** `AUTO_EXPOSURE_HISTOGRAM` на 100%-небесном кадре зажал экспозицию, `tonemap_lottes` мягче жмёт плечо светов (чем ACES в офлайне) и поднимает тёмное небо (`sky_sRGB 0.300` vs `0.167`), плюс в живом MC были активны `CLOUDS_CIRRUS`/виньетка. По решению пользователя экспозицию/ББ/тонмаппер в игре не трогаем — физический HDR-выход облаков уже выровнен!

*(Примечание: перед выходом `control_ticks` в живом Minecraft был в состоянии `freeze` на `time=1650, clear`, поза `(320, 121, 320, yaw=180, pitch=-35)`.)*

---

## 3. Оставшиеся фазы плана (продолжать отсюда)

### Фаза 2 — Вложенный двухкаскадный клипмап бесконечного мира + геймплейный стресс-тест
*(Дебаг-переключатель `#define CLOUDS_PHASE1_LES` сохраняем до полной приёмки Фазы 3, `tmp_les_1440.dat` удаляем в самом конце.)*
1. Перевести `cloud_scatter.csh` и `troposphere.glsl` с периодического тайла 6.4 км на **камерно-центрированный двухкаскадный клипмап с привязкой к мировой сетке** (`floor(cam_xz / cell) * cell`):
   - **Широкая грубая сетка (`64×64×16`, 28×28 км, шаг 437.5 м):** хранится в `bufferObject.5` (`CloudScatterState`, ~1.05 МБ), доступна в `troposphere.glsl` (в `world0/deferred.fsh` и `world0/deferred1.fsh` под `#version 430 compatibility`) для средних и дальних облаков (`~3.4..13.5 км`) с плавным кроссфейдом — убирает жёсткий обрыв поля на 3.2 км.
   - **Ближняя детальная сетка (`128×128×28`, 8×8 км, шаг 62.5 м):** хранится в `cloud_light_a_sampler`, сидируется трилинейно из широкой грубой сетки в мировых координатах + ближний `beam()`.
   - **Адаптивная нелинейная Z-сетка:** при процедурной погоде потолок адаптируется под текущую погоду (`~1.8–2.5 км` в ясные кучевые → `~5–6 км` в грозу/Cb), со сгущением слоёв Z внизу у LCL (`z = u^p`, `p ≈ 1.45` в высоком слое, `p = 1.0` на LES/низком слое).
   - **Дальний горизонт (`>13–14 км`):** плавный физический фолбэк (высота в слое + прямое затухание солнца + воздушная перспектива).
   - **Корректный сдвиг/сброс warm-start в `bufferObject.5`:** при сдвиге `coarse_origin` — реиндексировать `coarse_saved` по `delta_cells` (в пределах `[0..63]`), при телепорте (`|delta_cells| > 8`) / `/time set` / резкой смене погоды или потолка — мгновенный холодный сброс.
   - **Пересчёт по умолчанию:** полный пересчёт каждый кадр (8 coarse + 3 fine, ~1.0 мс, 0 лага на элитрах/телепорте); амортизацию включать только если стресс-тест превысит бюджет `4.0 мс`.
2. **Геймплейный стресс-тест** в `viewfinder`: ходьба/бег (отсутствие шиммера), полёт/элитры (отсутствие швов), телепорт / `/time set` (день → закат → ночь), 360° горизонт, `find_nan_source = 0`, `profile_frames ≤ 4.0 мс`.

### Фаза 3 — Форма и Up-Rez строго по Nubis, Cubed (Advances 2023) + новая чистая 6-режимная погода
*(Освещение оставляем наше принятое физическое PT-калиброванное Фазы 1; из `Nubis, Cubed` копируем моделинг, официальный 128³ шум, `ValueErosion`, `GetUprezzedVoxelCloudDensity`, `mProfile`/`mFull`, дистанционный LOD. Второй 3D-шум `cloud_detail.dat`/`colortex7` оставляем на диске нетронутым, но не используем.)*
1. **Официальный 3D-шум Nubis³ (`shaders/image/cloud_shape.dat`):** сконвертировать 128 официальных слайсов `NubisVoxelCloudNoise.001..128.tga` (локально в `/home/ultra119/photon-cloud-archive.V0zqjxUl/cloud_refs/repos/clouds/assets/nubis-voxel-clouds/Noise/Examples/TGA/`) в `128×128×128 RGBA8` `cloud_shape.dat` (`R/G` = Curly-Alligator low/high, `B/A` = Alligator low/high) с учётом ориентации осей (Z-up → Y-up).
2. **Новая чистая система погоды с нуля (6 состояний):** `Clear`, `Humilis`, `Cumulus`, `Stratocumulus`, `Overcast / Rain Nimbostratus`, `Thunder / Cumulonimbus + Anvil` + суточная смена по `worldDay` + ванильные `rainStrength`/`wetness`/`thunderStrength` + региональный климат; сохранить тонкий чистый интерфейс для верхних слоёв (`altocumulus.glsl`, `cirrus.glsl`, `noctilucent.glsl`) и `overcast`.
3. **Чистый `density.glsl` по `VoxelCloudSampler.cg`:**
   - Процедурное макро-поле `(DimensionalProfile, DetailType, DensityScale)` из новой чистой 2D-карты погоды (кэш в `colortex8.ba`) + высотные профили Nubis³ (плоский LCL, купола, слоистый покров, грозовая наковальня);
   - Дословный `GetUprezzedVoxelCloudDensity` (`ValueErosion`, `billowy_type_gradient = pow(P, 0.25)`, `HHF` folding вблизи, `pow` sharpening, дистанционное смягчение/эмуляция MIP для Iris `.dat`, ветер + `wind_shear` + лёгкое «кипение» по Y);
   - Разделение `mProfile = P * S` (дёшево для `cloud_scatter.csh` / `d0_sky_map`) и `mFull` (полный up-rez для `troposphere.glsl` и ближнего `cloud_sun_depth`) как в `VoxelCloudSampler.cg`!
4. Прогнать офлайн-сравнение **PT vs Новый RT** на погодных сценах + проверить живой Minecraft (скрины отдавать пользователю напрямую без собственного анализа/замеров по скринам).
5. **Только после приёмки Фазы 3:** удалить `#define CLOUDS_PHASE1_LES`, `customTexture.les_water_tex` и `shaders/image/tmp_les_1440.dat`.

### Фаза 4 — Чистка меню/профилей, полная валидация пака и финальная приёмка
1. Синхронно обновить `shaders/settings.glsl` (читать только целевые строки через `grep`!), `shaders/shaders.properties`, `shaders/lang/en_US.lang`:
   - вычистить мёртвую `CLOUDS_VOLUMETRIC_AMBIENT_STEPS` (и другие неиспользуемые опции старого рендера, если появятся, сохраняя `#ifdef`-декои для остающихся булевых опций);
   - проверить профили `Low` / `Medium` / `High` / `Ultra` / `Screenshot`.
2. Прогнать полный набор проверок:
   - `bash tools/shadercheck/run_checks.sh` → `matrix.py` = **0 ошибок** (все измерения `world0`/`world-1`/`world1`, `TAA`/`TAAU`, `VL`, `DISTANT_HORIZONS`/`VOXY`), `properties_lint.py` = **OK**;
   - `bash tools/offline/run.sh clouds --only base --verify ...` → инвариантность при сдвиге камеры и биомов;
   - `Iris reload` в живом Minecraft → **0 ошибок**, `find_nan_source` → **0 NaN/Inf**;
   - `profile_frames` в живом Minecraft (день, закат, гроза, ночь) → **≤ 4.0 мс макс** на всю облачную подсистему.
3. Собрать финальный парный PNG-лист **`PT (Эталон)` | `Новый RT (офлайн)` | `Живой Minecraft`** (день крупно, день средний, закат, дождь/гроза) + таблицу GPU мс и показать пользователю через `ask_question`. Коммит не создавать до подтверждения.
