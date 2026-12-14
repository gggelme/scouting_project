"""Interfaz para probar el recomendador.

Correr desde la raíz del proyecto:
    uv run --group ui streamlit run ui/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))  # para importar explain.py

from explain import aggregation_text, criterion_reason, filters_summary, player_explanation  # noqa: E402
from scouting.config import get_settings  # noqa: E402
from scouting.data.schema import ROLES  # noqa: E402
from scouting.features.pipeline import load_season_table  # noqa: E402
from scouting.query.parsers import embeddings_available, get_parser  # noqa: E402
from scouting.recommender.percentile import PercentileRecommender  # noqa: E402
from scouting.recommender.similarity import find_player, similar_players  # noqa: E402

st.set_page_config(page_title="Scouting", layout="wide")

EXAMPLES = [
    "lateral que regatee mucho y sobre todo que no pierda la pelota",
    "delantero de la premier que la meta y remate mucho",
    "volante central que recupere pelotas y no haga faltas",
    "central que gane de arriba y que no lo pasen",
    "extremo que se saque rivales de encima y tire buenos centros",
    "enganche con pase filtrado que cree ocasiones, más de 2000 minutos",
]


@st.cache_data
def season_table() -> pd.DataFrame:
    return load_season_table()


@st.cache_resource(show_spinner="Cargando parser (la primera vez con embeddings tarda unos segundos)…")
def parser(name: str):
    return get_parser(name)


# --------------------------------------------------------------------------- sidebar
cfg = get_settings()["recommender"]
with st.sidebar:
    st.header("Configuración")
    parser_opts = ["hybrid", "keyword", "embedding"] if embeddings_available() else ["keyword"]
    parser_name = st.selectbox("Parser", parser_opts,
                               help="keyword: solo palabras del catálogo. embedding: frase más parecida. "
                                    "hybrid: keywords y, si no hay match, embeddings.")
    aggregation = st.radio("Cómo combinar criterios", ["geometric", "mean"],
                           index=["geometric", "mean"].index(cfg["aggregation"]),
                           help="geometric = «Y» estricto (castiga puntos débiles). mean = compensa.")
    scope = st.radio("Percentil contra", ["pool", "role"],
                     index=["pool", "role"].index(cfg.get("percentile_scope", "pool")),
                     format_func=lambda s: "todo el pool" if s == "pool" else "su mismo rol")
    min_minutes = st.slider("Mínimo de minutos (por defecto)", 0, 3000, int(cfg["min_minutes"]), 100)
    top_k = st.slider("Cantidad de resultados", 5, 50, int(cfg["top_k"]))

season = season_table()
st.title("⚽ Scouting por lenguaje natural")
st.caption(f"{len(season):,} jugadores-temporada · {', '.join(sorted(season['competition'].unique()))} · "
           f"StatsBomb 2015/16".replace(",", "."))

tab_rec, tab_sim = st.tabs(["Buscar por descripción", "Jugadores parecidos"])

# --------------------------------------------------------------------------- recomendador
with tab_rec:
    def _use_example(text: str) -> None:
        st.session_state["query"] = text

    query = st.text_input("¿Qué jugador buscás? (escribí y apretá Enter)", key="query",
                          placeholder="ej: lateral que regatee mucho, sea muy ofensivo y tenga muchos goles")
    st.caption("O probá un ejemplo:")
    ex_cols = st.columns(3)
    for i, ex in enumerate(EXAMPLES):
        ex_cols[i % 3].button(ex, key=f"ex{i}", on_click=_use_example, args=(ex,), width="stretch")

    if query.strip():
        p = parser(parser_name)
        intent = p.parse(query)
        rec = PercentileRecommender(season, p.catalog, min_minutes, aggregation, scope)
        result = rec.recommend(intent, top_k)
        crits = result.used_criteria

        # ---- 1. qué entendí
        st.subheader("1 · Qué entendí")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown("**Filtros**")
            for line in filters_summary(intent, min_minutes):
                st.markdown(f"- {line}")
        with c2:
            st.markdown("**Criterios**")
            if not intent.criteria:
                st.info("No reconocí ningún criterio en la consulta.")
            for c in intent.criteria:
                st.markdown(f"- {criterion_reason(c, p.catalog)}")
        for u in intent.unmatched:
            st.warning(f"No entendí «{u}»: no se usó para rankear. Probá con otras palabras "
                       f"o agregalas en `config/feature_catalog.yaml`.")
        for w in intent.warnings:
            st.error(w)

        # ---- 2. cómo rankeé
        st.subheader("2 · Cómo rankeé")
        scope_txt = "contra **todo el pool**" if scope == "pool" else "contra los de **su mismo rol** dentro del pool"
        st.markdown(
            f"- Compiten **{result.pool_size}** jugadores que pasan los filtros.\n"
            f"- Para cada criterio calculé el **percentil** de cada jugador {scope_txt} "
            f"(en los criterios «bajo», invertido: el que menos tiene queda en 1).\n"
            f"- {aggregation_text(aggregation, crits)}")
        if not crits and result.pool_size:
            st.warning("Sin criterios utilizables, el ranking está ordenado solo por minutos. No es una recomendación.")
        if scope == "pool" and not intent.roles and crits:
            top_roles = result.ranking["role"].value_counts()
            if len(top_roles) and top_roles.iloc[0] >= 0.7 * len(result.ranking):
                st.info(f"El {top_roles.iloc[0]} de {len(result.ranking)} del top son **{top_roles.index[0]}** "
                        f"({ROLES.get(top_roles.index[0])}). Sin rol en la consulta, cada posición compite contra "
                        f"todas; probá «Percentil contra: su mismo rol» o nombrá una posición.")

        # ---- 3. resultado
        st.subheader(f"3 · Top {len(result.ranking)}")
        if result.ranking.empty:
            st.error("Nadie pasa los filtros. Revisá la liga, la posición o el mínimo de minutos.")
        else:
            df = result.ranking.copy()
            show = ["rank", "player_name", "team", "competition", "role", "minutes", "score"]
            colcfg = {
                "rank": st.column_config.NumberColumn("#", width="small"),
                "player_name": "Jugador", "team": "Equipo", "competition": "Liga", "role": "Rol",
                "minutes": st.column_config.NumberColumn("Min", format="%d"),
                "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.3f"),
            }
            for c in crits:
                label = p.catalog.label(c.feature)
                arrow = "↑" if c.direction == "high" else "↓"
                if c.feature not in show:  # ej. "minutes" ya es columna fija
                    show.append(c.feature)
                    colcfg[c.feature] = st.column_config.NumberColumn(f"{label} {arrow}", format="%.3f")
                show.append(f"{c.feature}__pct")
                colcfg[f"{c.feature}__pct"] = st.column_config.ProgressColumn(
                    f"pct {label}", min_value=0, max_value=1, format="%.2f")
            if "rank" not in df.columns:
                df.insert(0, "rank", range(1, len(df) + 1))
            st.dataframe(df[show], column_config=colcfg, hide_index=True, width="stretch")

            if crits:
                st.markdown("**Por qué cada uno**")
                for _, r in df.head(min(10, len(df))).iterrows():
                    with st.expander(f"#{int(r['rank'])} {r['player_name']} ({r['team']}) · score {r['score']:.3f}"):
                        st.markdown(player_explanation(r, crits, p.catalog, aggregation))
                        bars = pd.DataFrame({"percentil": [r[f"{c.feature}__pct"] for c in crits]},
                                            index=[p.catalog.label(c.feature) for c in crits])
                        st.bar_chart(bars, horizontal=True, height=60 + 35 * len(crits))

# --------------------------------------------------------------------------- similares
with tab_sim:
    name = st.text_input("Jugador de referencia", placeholder="ej: Messi, Kanté, Busquets")
    same_role = st.checkbox("Solo jugadores de su mismo rol")
    if name.strip():
        matches = find_player(season, name)
        if matches.empty:
            st.error(f"No encontré a «{name}».")
        else:
            opts = matches.sort_values("minutes", ascending=False)
            idx = st.selectbox("¿Cuál?", opts.index,
                               format_func=lambda i: f"{season.loc[i, 'player_name']} · {season.loc[i, 'team']} · "
                                                     f"{season.loc[i, 'role']} · {season.loc[i, 'minutes']:.0f} min")
            st.markdown(
                "Comparo 27 features de **estilo** (por 90 y porcentajes, sin minutos ni edad), estandarizadas, "
                "con **similitud coseno**: 1 = mismo perfil, 0 = nada que ver.")
            out = similar_players(season, idx, top_k, max(min_minutes, 1), same_role)
            st.dataframe(out, hide_index=True, width="stretch", column_config={
                "player_name": "Jugador", "team": "Equipo", "competition": "Liga", "role": "Rol",
                "minutes": st.column_config.NumberColumn("Min", format="%d"),
                "similarity": st.column_config.ProgressColumn("Similitud", min_value=0, max_value=1, format="%.3f"),
            })
