# Proyecto-Machine-Learning
Proyecto del Curso Machine Learning UCR (CI-0148): **Premier League Match Predictor**.
Predice el resultado de un partido (`FTR`: H / D / A) con Logistic Regression y Gradient Boosting,
usando solo información disponible antes del partido.

## Instalando el ambiente y dependencias para correr el sistema

```
python -m venv .venv
.venv\Scripts\activate          # en Windows
# source .venv/bin/activate     # en Mac/Linux
pip install -r requirements.txt
```

Dependencias principales: `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `matplotlib` y `pytest`.

## Regenerar los datos y correr los tests

Los parquet **no están en git**: se generan desde `data/raw/`. Después de clonar, desde la raíz del repo:

```
python src/concat_seasons.py    # data/raw/*.csv -> data/interim/matches_clean.parquet
pytest -v                       # todos los tests deben pasar
python src/features.py          # matches_clean.parquet -> data/processed/features.parquet
python src/quality_report.py    # -> docs/quality_report.txt
python src/eda.py               # -> docs/figures/*.png
```

`src/make_manifest.py` solo hay que correrlo si se editan a mano los CSV de `data/raw/`;
`update_data.py` ya lo ejecuta cuando hay datos nuevos.

## Uso: actualizar datos y predecir

Todos los comandos se corren desde la raíz del repo. Cada uno hace una sola cosa:

| Comando | Para qué sirve |
|---|---|
| `python src/update_data.py` | Deja los datos de la temporada en curso al día |
| `python src/predict.py "Arsenal" "Man City"` | Probabilidades H/D/A de **un partido que tú especificas** |
| `python src/predict_fixtures.py` | Predice **la próxima jornada** y genera un reporte |
| `python src/evaluate.py` | Reelige hiperparámetros y evalúa con walk-forward (lento) |

Flujo manual recomendado: primero `update_data.py` y después `predict_fixtures.py`.
Los nombres de equipo se normalizan con `team_names.py` (p. ej. `Man City`, no `Manchester City`).

### `update_data.py`: actualizar los datos

Baja `https://www.football-data.co.uk/mmz4281/<código>/E0.csv` de la temporada en curso (agosto 2026 a
julio 2027 es `2627`) y la guarda como `data/raw/season-<código>.csv`. Al empezar una temporada nueva el
código cambia solo y se crea el archivo nuevo. Opciones: `--force` (regenera aunque el CSV no cambie) y
`--season 2526` (otra temporada).

1. **Valida el CSV descargado**: columnas mínimas y que no traiga menos partidos que la copia local.
2. Si es idéntico al local, no hace nada.
3. Reemplaza el CSV y **prepara todo en memoria**: `matches_clean`, validación y features.
4. Si los datos pasan la validación, **publica** `matches_clean.parquet`, `features.parquet` y `MANIFEST.csv`.
   Si no, **restaura el CSV anterior** y no toca ningún parquet.

`validate.py` comprueba: índice 0..n-1, sin nulos en columnas base, orden por fecha, ninguna fecha futura,
`FTR` coherente con los goles, sin duplicados por temporada, 380 partidos por temporada completa (462 en
93/94 y 94/95) y máximo 20 equipos por temporada (22 en las dos primeras; detecta nombres sin normalizar).

El orquestador no predice ni reentrena: eso es de `predict*.py` y `evaluate.py`.

### `predict_fixtures.py`: próxima jornada

Descarga `https://www.football-data.co.uk/fixtures.csv` (copia en `data/external/fixtures.csv`; si falla la
red usa la última copia), se queda con la Premier (`Div == E0`), descarta los partidos ya jugados y predice
los de los próximos `--days` días (7 por defecto). También acepta `--file fixtures.csv` para no usar la red.

**Cuándo funciona.** Solo si `fixtures.csv` contiene partidos futuros. Ese archivo guarda la jornada vigente
y se renueva con retraso: pasada la jornada puede seguir mostrando los partidos ya jugados hasta que
football-data lo actualice (el 30/11/2026 todavía contenía la jornada del 27-29/11). En ese caso el script
avisa que no hay partidos pendientes y termina sin generar reporte. Lo habitual es correrlo a mitad de semana.
`predict.py` no depende de este archivo.

**Dos condiciones para que la predicción sea confiable:**
- Los resultados recientes deben estar en `matches_clean`; si no, Elo y forma van desactualizados
  (el script avisa si los datos tienen más de 10 días).
- Un equipo no puede aparecer dos veces en la misma tanda: su segundo partido dependería de un resultado que
  todavía no existe. Se conserva el primero y se avisa de los omitidos.

Salidas:
- `docs/predictions/AAAA-MM-DD.md`: reporte con probabilidades H/D/A, pronóstico, `elo_diff` y si los dos
  modelos coinciden.
- `docs/predictions/predictions_log.csv`: historial acumulado, con la fecha de generación y `datos_hasta`,
  para comparar más adelante con los resultados reales.

### `predictor.py`: núcleo compartido

`predict.py` y `predict_fixtures.py` usan `predecir_partidos(m, fx)`:

1. **`agregar_partidos`** agrega los partidos a predecir al final de `matches_clean`, un día después del
   último partido jugado, con marcador de relleno 0-0. Ese marcador no afecta las features del propio partido
   (todo usa solo partidos anteriores) ni, al no repetirse equipos, las de los demás.
2. Se calculan las features con `build_features` en un solo pase; las filas anteriores sirven de
   entrenamiento, así que nunca depende de un `features.parquet` desactualizado.
3. Se entrenan Logistic Regression y Gradient Boosting con todo el historial y los hiperparámetros del
   último fold de `docs/results_by_season.csv`.
4. El resultado es el ensamble 50/50 (equivale a `ensemble_avg` de `evaluate.py`, no al ensamble con `w`
   elegido por validación).

`tests/test_predict_fixtures.py` comprueba que las features de un partido tratado como fixture son idénticas
a las del pipeline completo.

## Estructura

```
data/raw/          33 CSV de DataHub (93/94-25/26) + season-2627.csv de football-data (temporada en curso) + MANIFEST.csv
data/interim/      matches_clean.parquet (generado, ignorado por git)
data/processed/    features.parquet, predictions.parquet (generados, ignorados por git)
data/external/     fixtures.csv (descargado por predict_fixtures.py)
docs/data_card.md  fuente, decisiones y su justificación
docs/fase2_preparacion_datos.tex / .pdf   informe de la Fase 2
docs/quality_report.txt   faltantes y clases (generado)
docs/results_by_season.csv   métricas e hiperparámetros por fold (generado por evaluate.py)
docs/predictions/  reportes por fecha y predictions_log.csv (generados por predict_fixtures.py)
docs/figures/      figuras del EDA (generadas por src/eda.py, usadas por el informe)
src/
  sources.py          URLs de football-data, código de temporada y descarga HTTP
  concat_seasons.py   une las temporadas y limpia (build_matches / main) -> matches_clean.parquet
  team_names.py       diccionario de normalización de nombres
  validate.py         validaciones de datos (CSV crudo y matches_clean)
  features.py         todas las features y build_features (ver abajo)
  pipeline.py         preparar() calcula y valida en memoria; publicar() escribe los derivados
  update_data.py      actualiza la temporada en curso (solo datos)
  make_manifest.py    genera data/raw/MANIFEST.csv (conserva url y fecha de los archivos sin cambios)
  splits.py           particiones walk-forward
  models.py           pipelines de Logistic Regression y Gradient Boosting
  metrics.py          log loss, RPS, Brier, ECE y accuracy
  evaluate.py         evaluación walk-forward, selección de hiperparámetros y ensamble
  predictor.py        núcleo compartido de las predicciones
  predict.py          un partido especificado a mano
  predict_fixtures.py próxima jornada + reporte
  quality_report.py   reporte de faltantes y distribución de clases
  eda.py              figuras del análisis exploratorio
  names_conventions_detections.py, takes_coutes.py   scripts de exploración, fuera del pipeline
tests/             un archivo por paso del pipeline
```

`data/raw/` no se edita a mano, con una excepción: `update_data.py` reemplaza el CSV de la temporada en curso.

## `matches_clean.parquet`

12,814 partidos al 23/11/2026 (462 en 93/94 y 94/95, 380 en cada temporada completa hasta 25/26 y 110 de
26/27, que está en curso), 24 columnas. El total crece con cada actualización.

- `Date` ya es datetime. El parseo acepta ISO, `dd/mm/yyyy` y `dd/mm/yy`, y falla si aparece otro formato.
- Nombres de equipo normalizados con `team_names.py` (nombres canónicos = los de DataHub).
- Ordenado por `["Date", "HomeTeam"]` con índice 0..n-1. **Ese índice es el `match_id`** que usan todas las features para volver a unirse.

## Features (`src/features.py`)

| Función | Entrada → salida | Qué hace |
|---|---|---|
| `to_long(m)` | 1 fila por partido → 2 filas (una por equipo) | `team`, `opponent`, `is_home`, `gf`, `ga`, tiros, `points` desde la perspectiva de cada equipo |
| `compute_elo(m)` | 1 fila por partido | `elo_home`, `elo_away`, `elo_diff` **antes** del partido |
| `add_form(long)` | formato largo | `form_points/gf/ga` (últimos 5) y `form_venue_*` (últimos 5 en la misma condición) |
| `add_shots(long)` | formato largo | `roll_shots_for/against`, `roll_sot_for/against` (últimos 5) |
| `add_flag(long)` | formato largo | `pocos_partidos` = 1 si el equipo aún no tiene 5 partidos previos (de resultados o de tiros) |
| `fill_prior(long)` | formato largo | rellena los `NaN` con la media de la liga hasta la fecha anterior (por sede en `form_venue_*`) |
| `to_wide(long, cols)` | formato largo → 1 fila por partido | columnas `home_*` y `away_*`, índice = `match_id` |
| `add_diffs(wide)` | 1 fila por partido | `diff_* = home_* - away_*` para las 10 features de `TEAM_COLS` |
| `build_features(m)` | `matches_clean` → `features.parquet` | encadena todo, une Elo y el target `FTR`, filtra el burn-in **al final** y descarta la primera jornada sin prior |

Parámetros del Elo: 1500 inicial, K = 20, +60 de localía, 80% de arrastre entre temporadas,
ascendidos con el promedio de los descendidos. La forma y los tiros cruzan temporadas (la ventana no se reinicia en agosto).

**Resultado:** `features.parquet` tiene 9,981 partidos (2000/01 a 26/27 en curso, al 23/11/2026) y 39 columnas.
Con las 26 temporadas completas 2000/01-2025/26 eran 9,871; se descartan 9 partidos, los de la primera
jornada de 2000/01, que no tienen ningún partido previo con tiros ni para calcular un prior.

**`MODEL_COLS`** son las columnas que reciben **ambos** modelos: `elo_diff`, las 10 `diff_*` y las banderas
`home_pocos_partidos` y `away_pocos_partidos`. No se meten `home_x` ni `away_x` junto con `diff_x`
(colinealidad perfecta para Logistic Regression).

### Reglas contra fuga de información

1. **Toda feature usa solo partidos anteriores.** Cualquier ventana móvil pasa por `rolling_prev`, que hace `shift(1)` antes del `rolling`. El valor previo (`fill_prior`) usa solo fechas estrictamente anteriores.
2. **Se calcula sobre todas las temporadas y se filtra al final.** 93/94-99/00 son burn-in (`TRAIN_START = 2000`): alimentan el Elo y la forma pero no entran a entrenamiento. Filtrar antes de calcular rompe el Elo sin dar error (`test_burn_in_aplicado` lo detecta).
3. **Cada feature nueva lleva tests de recálculo y de perturbación**, como en `test_form.py` y `test_tiros.py`: recalcular a mano filas al azar con datos previos, y alterar un partido y comprobar que nada anterior cambia.
4. Columnas del mismo partido (tiros, corners, tarjetas, medio tiempo) nunca como feature directa. Ver `docs/data_card.md`.
5. **El relleno de faltantes va después del `rolling`**, nunca antes, y siempre acompañado de la bandera `pocos_partidos`.
6. **Los partidos a predecir se tratan como cualquier otro**: entran al final con marcador de relleno y sus features salen solo de partidos anteriores. `test_predict_fixtures.py` lo verifica contra el pipeline completo.

## Particiones y modelos

- `splits.py`: `walk_forward_splits(feats)` genera un `Fold` por temporada de prueba (2020/21 a 2025/26), entrenando con todo lo anterior.
  Dentro del entrenamiento, la última temporada es la validación interna para hiperparámetros; nunca se usa la de prueba.
  Cada fold verifica con un `assert` que `max(fecha_train) < min(fecha_test)`.
- 2020/21 (sin público) se marca como atípica (`test_atypical`, `val_atypical`), pero no se excluye. Al probar en 2021/22, la validación interna cae en 2020/21.
- `models.py`: `get_xy` devuelve siempre `MODEL_COLS`. `make_logreg()` lleva `StandardScaler` dentro del `Pipeline` (se ajusta solo con el entrenamiento de cada fold);
  `make_gboost()` no escala.
- `evaluate.py` compara baseline de frecuencias, Elo, Logistic Regression, Gradient Boosting y dos ensambles
  (con peso elegido por validación y 50/50). La temporada en curso no entra en la evaluación walk-forward:
  solo se usa como entrenamiento al predecir.

## Estado

### Completado (Fase 2)
- **Ingesta:** estructura del repo, CSV crudos, `MANIFEST.csv`, `requirements.txt`.
- **Limpieza:** concatenación, parseo de fechas, nombres, orden cronológico, validaciones (tests) y `matches_clean.parquet`.
- **Columnas permitidas:** lista de prohibidas, cuotas (el mirror no las trae) y `Referee` excluida. Anotado en el data card.
- **Features:** formato largo, Elo, burn-in, forma reciente, promedios de tiros, diferencias local menos visitante, bandera `pocos_partidos`, valor previo y `build_features` + `features.parquet`.
- **Particiones:** walk-forward 2020/21-2025/26, validación interna y 2020/21 marcada como atípica.
- **Preprocesamiento:** pipelines con las mismas columnas para ambos modelos.
- **Calidad:** tests de recálculo y perturbación (Elo, forma, tiros, bandera y valor previo), assert por fold, reporte de calidad.
- **EDA:** H/D/A por temporada, victoria según Elo por localía, matriz de correlación.
- **Documentos:** data card, README e informe de la fase (`docs/fase2_preparacion_datos.pdf`).

### Completado (herramientas de operación)
- **Actualización de datos** de la temporada en curso con validación y rollback (`update_data.py`).
- **Predicción** de un partido (`predict.py`) y de la próxima jornada con reporte y log (`predict_fixtures.py`).
- Tests de `validate.py` y de paridad de features para partidos futuros.

### Pendiente
- **Corregir el informe de la Fase 1 destacando secciones como revisión literaria y referencias.**
- `evaluar_log.py`: cruzar `predictions_log.csv` con los resultados reales para medir el modelo en vivo
  (hacen falta ~100 partidos, unas 10 jornadas, para sacar conclusiones).
- Avisar en `predict_fixtures.py` cuando `fixtures.csv` contenga partidos jugados cuyos resultados aún no
  están en `matches_clean`.
- Unificar los tests de datos de `test_partidos_por_temporada.py` con `validate.py` (hoy las reglas están duplicadas).
- Decidir dónde queda `check_rollback.py` y si `data/external/fixtures.csv` va al `.gitignore`.
- Automatizar la corrida semanal (por ahora todo es manual).