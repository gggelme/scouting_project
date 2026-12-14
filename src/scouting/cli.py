"""Línea de comandos: `uv run scouting --help`."""

from __future__ import annotations

import logging

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="Scouting de fútbol: recomendación de jugadores a partir de consultas en lenguaje natural.",
                  no_args_is_help=True)
evaluate_app = typer.Typer(help="Evaluación del sistema.", no_args_is_help=True)
app.add_typer(evaluate_app, name="evaluate")
console = Console()


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore", "sentence_transformers", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# --------------------------------------------------------------------------- datos
@app.command()
def ingest(
    limit: int = typer.Option(None, help="Bajar solo N partidos (repartidos entre ligas) para probar."),
    workers: int = typer.Option(None, help="Descargas en paralelo."),
):
    """Descarga partidos del proveedor configurado y los guarda en formato canónico."""
    _setup_logging(True)
    from scouting.data.ingest import ingest as run

    df = run(limit=limit, max_workers=workers)
    console.print(df.groupby("competition")["match_id"].nunique().rename("partidos").to_frame())


@app.command("build-features")
def build_features():
    """player_match -> player_season con todas las features."""
    _setup_logging(True)
    from scouting.data.ingest import load_player_match
    from scouting.features.pipeline import build_and_save

    season = build_and_save(load_player_match())
    console.print(f"[green]{len(season)} jugadores-temporada, {season.shape[1]} columnas")


@app.command("export-players")
def export_players():
    """Genera data/external/player_metadata.csv para completar fechas de nacimiento."""
    from scouting.data.enrichment import export_player_template
    from scouting.features.pipeline import load_season_table

    console.print(f"Plantilla en {export_player_template(load_season_table())}")


# --------------------------------------------------------------------------- consulta
def _print_intent(intent, catalog) -> None:
    console.print(f"\n[bold]Consulta:[/] {intent.query}")
    if intent.roles:
        console.print(f"  Posiciones: {', '.join(intent.roles)}")
    if intent.competitions:
        console.print(f"  Ligas: {', '.join(intent.competitions)}")
    if intent.min_minutes:
        console.print(f"  Mínimo de minutos: {intent.min_minutes:.0f}")
    if intent.max_age or intent.min_age:
        console.print(f"  Edad: {intent.min_age or ''} - {intent.max_age or ''}")
    for c in intent.criteria:
        arrow = "↑ alto" if c.direction == "high" else "↓ bajo"
        extra = f" (sim={c.similarity:.2f})" if c.similarity is not None else ""
        w = f" x{c.weight:g}" if c.weight != 1 else ""
        console.print(f"  [cyan]{catalog.label(c.feature)}[/] {arrow}{w}  ← '{c.text}' [{c.method}{extra}]")
    for u in intent.unmatched:
        console.print(f"  [yellow]No entendí:[/] '{u}'")
    for w in intent.warnings:
        console.print(f"  [red]Aviso:[/] {w}")


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}"
    return str(v)


@app.command()
def recommend(
    query: str = typer.Argument(..., help="Lo que buscás, en lenguaje natural."),
    top: int = typer.Option(None, "--top", "-k"),
    parser: str = typer.Option(None, help="keyword | embedding | hybrid | auto"),
    min_minutes: float = typer.Option(None, help="Mínimo de minutos para entrar al pool."),
    aggregation: str = typer.Option(None, help="geometric | mean"),
    scope: str = typer.Option(None, help="pool (percentil contra todos) | role (contra su mismo rol)"),
):
    """Recomienda jugadores para una consulta en lenguaje natural."""
    _setup_logging(False)
    from scouting.features.pipeline import load_season_table
    from scouting.query.parsers import get_parser
    from scouting.recommender.percentile import PercentileRecommender

    p = get_parser(parser)
    rec = PercentileRecommender(load_season_table(), p.catalog, min_minutes, aggregation, scope)
    intent = p.parse(query)
    result = rec.recommend(intent, top)
    _print_intent(result.intent, p.catalog)

    table = Table(title=f"Top {len(result.ranking)} de {result.pool_size} jugadores elegibles")
    for col in ["#", "Jugador", "Equipo", "Liga", "Rol", "Min", "Score"]:
        table.add_column(col)
    for c in result.used_criteria:
        table.add_column(p.catalog.label(c.feature) + "\n(valor · pct)", justify="right")
    for _, r in result.ranking.iterrows():
        cells = [str(r.get("rank", "")), r["player_name"], r["team"], r["competition"], r["role"],
                 f"{r['minutes']:.0f}", f"{r['score']:.3f}"]
        cells += [f"{_fmt(r[c.feature])} · {r[c.feature + '__pct'] * 100:.0f}" for c in result.used_criteria]
        table.add_row(*cells)
    console.print(table)


@app.command()
def similar(
    name: str = typer.Argument(..., help="Nombre (o parte) del jugador."),
    top: int = typer.Option(10, "--top", "-k"),
    same_role: bool = typer.Option(False, help="Solo jugadores del mismo rol."),
    min_minutes: float = typer.Option(900),
):
    """Jugadores con estilo parecido a otro."""
    from scouting.features.pipeline import load_season_table
    from scouting.recommender.similarity import find_player, similar_players

    season = load_season_table()
    matches = find_player(season, name)
    if matches.empty:
        raise typer.BadParameter(f"No encontré a '{name}'")
    if len(matches) > 1:
        console.print("[yellow]Varios resultados, uso el de más minutos:[/] "
                      + ", ".join(matches["player_name"] + " (" + matches["team"] + ")"))
    idx = matches["minutes"].idxmax()
    target = season.loc[idx]
    out = similar_players(season, idx, top, min_minutes, same_role)
    table = Table(title=f"Parecidos a {target['player_name']} ({target['team']}, {target['role']})")
    for col in ["Jugador", "Equipo", "Liga", "Rol", "Min", "Similitud"]:
        table.add_column(col)
    for _, r in out.iterrows():
        table.add_row(r["player_name"], r["team"], r["competition"], r["role"], f"{r['minutes']:.0f}",
                      f"{r['similarity']:.3f}")
    console.print(table)


# --------------------------------------------------------------------------- evaluación
def _df_table(df: pd.DataFrame, title: str) -> Table:
    t = Table(title=title)
    for c in df.columns:
        t.add_column(str(c))
    for _, r in df.iterrows():
        t.add_row(*[f"{v:.3f}" if isinstance(v, float) else str(v) for v in r])
    return t


@evaluate_app.command("parser")
def eval_parser(
    parsers: str = typer.Option("keyword,embedding,hybrid", help="Lista separada por comas."),
    details: bool = typer.Option(False, help="Mostrar errores por consulta."),
):
    """Precisión/recall del parser contra evaluation/labeled_queries.yaml."""
    _setup_logging(False)
    from scouting.evaluation.parser_eval import evaluate_parser, summarize
    from scouting.query.parsers import get_parser

    summary = {}
    for name in parsers.split(","):
        res = evaluate_parser(get_parser(name.strip()))
        summary[name] = summarize(res)
        if details:
            bad = res[res["f1"] < 1][["query", "missing", "extra"]]
            console.print(_df_table(bad, f"Errores de {name}"))
    console.print(_df_table(pd.DataFrame(summary).T.reset_index(names="parser"), "Parser vs gold"))


@evaluate_app.command("ranking")
def eval_ranking(
    parsers: str = typer.Option("keyword,embedding,hybrid"),
    k: int = typer.Option(10),
):
    """¿Cuánto cambia el top-k por los errores del parser? (nDCG vs interpretación correcta)."""
    _setup_logging(False)
    from scouting.evaluation.ranking_eval import evaluate_ranking
    from scouting.features.pipeline import load_season_table
    from scouting.query.parsers import get_parser
    from scouting.recommender.percentile import PercentileRecommender

    season = load_season_table()
    summary = {}
    for name in parsers.split(","):
        p = get_parser(name.strip())
        res = evaluate_ranking(p, PercentileRecommender(season, p.catalog), k=k)
        summary[name] = res.drop(columns="query").mean()
    console.print(_df_table(pd.DataFrame(summary).T.reset_index(names="parser"), f"Fidelidad del top-{k}"))


@evaluate_app.command("stability")
def eval_stability(top: int = typer.Option(60)):
    """Confiabilidad split-half de cada feature (¿rasgo del jugador o ruido?)."""
    _setup_logging(False)
    from scouting.data.ingest import load_player_match
    from scouting.evaluation.stability import feature_stability
    from scouting.query.catalog import load_catalog

    cat = load_catalog()
    feats = [f for f in cat.features if f not in ("minutes", "age")]
    res = feature_stability(load_player_match(), feats)
    res.insert(1, "label", res["feature"].map(cat.label))
    console.print(_df_table(res.head(top), "Estabilidad split-half (Spearman)"))


@evaluate_app.command("sanity")
def eval_sanity(parser: str = typer.Option(None)):
    """Chequeos de cordura con jugadores conocidos (evaluation/sanity_checks.yaml)."""
    _setup_logging(False)
    from scouting.evaluation.sanity import run_sanity
    from scouting.features.pipeline import load_season_table
    from scouting.query.parsers import get_parser
    from scouting.recommender.percentile import PercentileRecommender

    p = get_parser(parser)
    res = run_sanity(p, PercentileRecommender(load_season_table(), p.catalog))
    console.print(_df_table(res, f"Sanity checks: {res['pass'].sum()}/{len(res)} OK"))


def main() -> None:
    app()
