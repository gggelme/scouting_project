# Scouting de fútbol con lenguaje natural

Un usuario sin conocimientos técnicos escribe lo que busca:

> *"Un jugador que haya jugado mucho tiempo, sea joven, regatee mucho y pierda poco balón"*

y el sistema devuelve un ranking de jugadores de la temporada 2015/16 (Premier League,
La Liga, Serie A y Ligue 1, datos abiertos de StatsBomb), explicando **qué entendió** y
**por qué** recomienda a cada uno.

## Instalación

Requiere [uv](https://docs.astral.sh/uv/). Python lo instala uv.

```bash
uv sync --all-extras          # incluye el modelo de embeddings (torch, ~1 GB)
# o, sin embeddings (solo parser por palabras clave):
uv sync
```

## Uso

```bash
uv run scouting ingest              # baja ~1.500 partidos (~5 min) -> data/processed/player_match.parquet
uv run scouting build-features      # -> data/processed/player_season.parquet

uv run scouting recommend "lateral de la Premier que tire centros y que no lo pasen fácil"
uv run scouting recommend "volante central que intercepte y sobre todo cuide la pelota" --scope role
uv run scouting similar "Kanté" --same-role

uv run scouting evaluate parser --details
uv run scouting evaluate ranking
uv run scouting evaluate stability
uv run scouting evaluate sanity

uv run pytest
```

`uv run scouting ingest --limit 40` baja solo 40 partidos, para probar rápido.

## Arquitectura

```
  Proveedor de datos           Contrato canónico         Features                 Consulta                Ranking
 ┌──────────────────┐       ┌──────────────────┐    ┌──────────────────┐   ┌───────────────────┐   ┌──────────────────┐
 │ StatsBomb (hoy)  │──────▶│ player_match     │───▶│ player_season    │   │ texto del usuario │   │ percentiles      │
 │ API paga (mañana)│ parse │ 1 fila/jugador/  │agg │ + per90, ratios, │   │  → preprocess     │──▶│ ponderados       │
 │ CSV, Wyscout...  │       │ partido          │ +FE│ suavizado, edad  │──▶│  → parser         │   │ (pool filtrado)  │
 └──────────────────┘       └──────────────────┘    └──────────────────┘   │  → QueryIntent    │   └──────────────────┘
   data/providers/            data/schema.py          features/            └───────────────────┘     recommender/
                                                                              query/ + config/feature_catalog.yaml
```

| Carpeta | Qué hace | Cuándo tocarla |
|---|---|---|
| `config/settings.yaml` | ligas, umbrales, parser, modelo | cambiar de contexto |
| `config/feature_catalog.yaml` | **vocabulario**: qué frases mapean a qué feature, posiciones, ligas | mejorar el entendimiento de consultas |
| `src/scouting/data/schema.py` | **contrato** `player_match`: la frontera entre datos y modelo | casi nunca |
| `src/scouting/data/providers/` | un adaptador por fuente de datos | sumar una fuente |
| `src/scouting/features/engineering.py` | registro de features (`@feature`) | feature engineering |
| `src/scouting/query/` | texto → `QueryIntent` (3 parsers) | mejorar el parser |
| `src/scouting/recommender/` | `QueryIntent` → ranking; "parecidos a X" | cambiar el algoritmo |
| `src/scouting/evaluation/` + `evaluation/` | métricas y sets de evaluación | siempre que cambies algo |
| `notebooks/01_eda_features.py` | EDA + sandbox de features | explorar |

### Cambiar de proveedor de datos

1. Crear `src/scouting/data/providers/<nuevo>/provider.py` heredando de `DataProvider`
   (dos métodos: `list_matches` y `fetch_match_stats`).
2. Su único trabajo es producir filas con las columnas de `schema.py`. Si la fuente no tiene
   algún dato (por ejemplo xG), la columna va con NaN y el sistema avisa en vez de romperse.
3. Registrarlo en `data/registry.py` y ponerlo en `settings.yaml`.

Features, parser, recomendador y evaluación no cambian.

## Cómo funciona

1. **Preprocesamiento** (`query/preprocess.py`): normaliza, extrae filtros con reglas
   ("sub 23", "más de 2000 minutos"), posiciones ("lateral", "nueve", "volante central") y
   ligas, y parte el resto en cláusulas ("regatee mucho", "pierda poco balón"). Detecta
   negaciones ("poco", "no", "sin") e importancia ("sobre todo" pesa ×2).
2. **Parser** (`query/parsers.py`): decide a qué feature corresponde cada cláusula.
   - `keyword`: reglas con el vocabulario del catálogo. Preciso, pero solo entiende lo que está escrito.
   - `embedding`: vectoriza la cláusula con un modelo multilingüe
     (`paraphrase-multilingual-MiniLM-L12-v2`) y busca la frase de ejemplo más parecida
     (similitud coseno). Entiende paráfrasis, pero confunde conceptos cercanos.
   - `hybrid` (default): keywords primero; si no hay match, embeddings.
   - La dirección (alto/bajo) siempre la deciden reglas. Los embeddings no distinguen bien
     "pierde mucho" de "pierde poco".
3. **Recomendador** (`recommender/percentile.py`): para cada criterio calcula el percentil
   del jugador dentro del pool (mínimo 900 minutos y los filtros pedidos), lo invierte si
   el criterio es "bajo", y combina con **media geométrica ponderada**. Así se castiga a quien
   es muy malo en algo de lo pedido, que es lo que significa la "y" de la consulta.
   - `--scope role`: percentil contra su mismo rol ("pierde poca pelota *para ser extremo*").
   - `--aggregation mean`: compensatoria (un 99 en algo tapa un 10 en otra cosa).

Esto **no es un modelo entrenado**: es un sistema basado en contenido (content-based), que
es lo correcto cuando no hay historial de usuarios. "Entrenar" acá significa ajustar el
vocabulario, las features y los hiperparámetros (umbral de similitud, agregación, scope)
**midiendo** con la evaluación de abajo.

## Evaluación: ¿cómo sé si recomienda bien?

Sin etiquetas de "este jugador era el correcto", la evaluación se hace por partes. Cada una
responde una pregunta distinta:

| Nivel | Pregunta | Comando | Métrica |
|---|---|---|---|
| 1. Parser | ¿Entendió lo que pedí? | `evaluate parser` | precision / recall / F1 de (feature, dirección) contra `evaluation/labeled_queries.yaml` |
| 2. Ranking | ¿Cuánto cambian los errores del parser al top-10? | `evaluate ranking` | nDCG@10 y overlap@10 contra el ranking con la interpretación correcta |
| 3. Features | ¿La feature mide al jugador o es ruido? | `evaluate stability` | correlación split-half (partidos pares vs impares) dentro del rol |
| 4. Cordura | ¿Pasa lo obvio? (Kanté recupera, Suárez hace goles) | `evaluate sanity` | % de chequeos OK en `evaluation/sanity_checks.yaml` |
| 5. Humano | ¿Le sirve al scout? | *(pendiente)* | precision@k con juicios de expertos, o clicks/guardados (feedback implícito) |

Resultados actuales:

| Parser | Precision | Recall | F1 | nDCG@10 |
|---|---|---|---|---|
| keyword | 0.85 | 0.78 | 0.81 | 0.80 |
| embedding | 0.63 | 0.63 | 0.63 | 0.74 |
| **hybrid** | 0.83 | 0.85 | **0.84** | **0.87** |

Sanity checks: 6/6.

**Ojo con el sobreajuste.** El set etiquetado ya se usó para corregir bugs, así que esas cifras
son optimistas. Lo correcto es tener dos sets: `dev`, para iterar, y `test`, que no se mira
hasta el final. El próximo paso es escribir 30 consultas nuevas que nadie haya visto
(mejor si las escribe otra persona) como `test`.

Lo que **ninguna** métrica automática responde es si la recomendación es *útil*. Para eso:
mostrar el top-10 de 20-30 consultas a alguien que sepa de fútbol, que marque cada jugador
como relevante o no, y calcular precision@10 / nDCG@10 con esas etiquetas. En producción,
lo mismo con feedback implícito (a quién abre, guarda o descarta el usuario).

## Feature engineering

Flujo recomendado (ver la sección 6 de `notebooks/01_eda_features.py`):

1. Crear la feature en el notebook.
2. Mirar su **estabilidad** (`feature_stability`). Si r < 0.4 dentro del rol, es mayormente ruido.
3. Mirar su **correlación** con las existentes. Si es > 0.9 con otra, no aporta nada nuevo.
4. Si vale la pena: agregarla con `@feature` en `features/engineering.py` y sumar frases en
   `config/feature_catalog.yaml`.

Hallazgos hasta ahora:

- "Definición" (goles − xG) tiene estabilidad ≈ 0: es ruido. Los goles/90 dan 0.18 y el
  npxG/90 da 0.46, así que el xG describe mejor al jugador que los goles.
- Los % con pocos intentos se suavizan hacia la media de la liga (suavizado bayesiano),
  así nadie aparece como "el mejor regateador" por un 2/2.
- Regates/90 y % de pérdida correlacionan 0.85: "regatea mucho y pierde poco" pide dos cosas
  que van en contra. Es una consulta difícil por naturaleza.
- El ajuste por posesión (PAdj) mejora un poco la estabilidad de las acciones defensivas
  (0.66 → 0.68). Es candidata a pasar al pipeline.

## Limitaciones conocidas

- **Edad**: StatsBomb no trae fecha de nacimiento. `uv run scouting export-players` genera
  `data/external/player_metadata.csv` para completar `birth_date`; al rehacer
  `build-features` aparece la columna `age` y "joven" / "sub 23" empiezan a funcionar.
- **Bundesliga 2015/16**: StatsBomb solo publicó los 34 partidos del Leverkusen, por eso se
  usa Ligue 1 (completa) como cuarta liga.
- **Velocidad, físico, valor de mercado**: no se pueden medir con datos de eventos.
  El parser avisa en vez de inventar.
- **Rol**: es la posición más frecuente en los eventos del jugador. Los jugadores
  polifuncionales quedan en un solo rol.
- El parser por keywords usa prefijos, no un stemmer real: "conduzca" no matchea `conduc*`.
