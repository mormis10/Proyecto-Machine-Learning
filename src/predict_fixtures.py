import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from features import CLEAN, ROOT
from predictor import predecir_partidos
from sources import FIXTURES_URL, http_get
from team_names import normalize_team

FIXTURES_CACHE = ROOT / "data/external/fixtures.csv"
REPORT_DIR = ROOT / "docs/predictions"
LOG = REPORT_DIR / "predictions_log.csv"



def descargar_fixtures():
    FIXTURES_CACHE.parent.mkdir(parents=True, exist_ok=True)
    try:
        FIXTURES_CACHE.write_bytes(http_get(FIXTURES_URL))
    except Exception as e:
        if not FIXTURES_CACHE.exists():
            sys.exit(f"No pude bajar {FIXTURES_URL} ({e}) y no hay copia local. Usa --file.")
        print(f"AVISO: no pude bajar fixtures ({e}); uso la copia local.", file=sys.stderr)
    return FIXTURES_CACHE


def leer_fixtures(path):
    df = pd.read_csv(path, encoding="utf-8-sig", encoding_errors="replace").dropna(how="all")
    if "Div" in df.columns:
        df = df[df["Div"] == "E0"]
    df = df.reindex(columns=["Date", "Time", "HomeTeam", "AwayTeam"]).dropna(subset=["Date", "HomeTeam", "AwayTeam"])
    s = df["Date"].astype(str).str.strip()
    fecha = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce").fillna(
        pd.to_datetime(s, format="%d/%m/%y", errors="coerce"))
    if fecha.isna().any():
        raise ValueError(f"Fechas con formato desconocido: {s[fecha.isna()].unique()[:5]}")
    df["Date"] = fecha
    for c in ["HomeTeam", "AwayTeam"]:
        df[c] = df[c].map(normalize_team)
    return df.reset_index(drop=True)


def proximos(fx, m, dias, hoy):
    fx = fx[(fx["Date"] >= hoy) & (fx["Date"] <= hoy + pd.Timedelta(days=dias))].copy()
    fx["SeasonStart"] = fx["Date"].map(lambda d: d.year if d.month >= 7 else d.year - 1)

    jugados = set(zip(m["SeasonStart"], m["HomeTeam"], m["AwayTeam"]))
    ya = np.array([(s, h, a) in jugados for s, h, a in zip(fx["SeasonStart"], fx["HomeTeam"], fx["AwayTeam"])],
                  dtype=bool)
    fx = fx[~ya]

    conocidos = set(m["HomeTeam"]) | set(m["AwayTeam"])
    desconocido = ~(fx["HomeTeam"].isin(conocidos) & fx["AwayTeam"].isin(conocidos))
    if desconocido.any():
        print("AVISO: equipos no reconocidos (revisa team_names.py), se omiten:\n"
              + fx.loc[desconocido, ["HomeTeam", "AwayTeam"]].to_string(index=False), file=sys.stderr)
    return fx[~desconocido].sort_values(["Date", "HomeTeam"]).reset_index(drop=True)


def un_partido_por_equipo(fx):
    usados, keep = set(), []
    for h, a in zip(fx["HomeTeam"], fx["AwayTeam"]):
        ok = h not in usados and a not in usados
        keep.append(ok)
        if ok:
            usados |= {h, a}
    keep = np.array(keep, dtype=bool)
    omitidos = fx[~keep]
    if not omitidos.empty:
        print(f"AVISO: {len(omitidos)} partido(s) omitidos por depender de un partido previo aún no jugado.",
              file=sys.stderr)
    return fx[keep].reset_index(drop=True)


def armar_resultado(fx, X, P):
    ens = P["ensemble"]
    res = fx.copy()
    res.index = X.index
    res["pH"], res["pD"], res["pA"] = ens["H"], ens["D"], ens["A"]
    clase = ens.idxmax(axis=1)
    res["pick"] = [{"H": h, "D": "Empate", "A": a}[c] for c, h, a in zip(clase, res["HomeTeam"], res["AwayTeam"])]
    res["acuerdo"] = P["logreg"].idxmax(axis=1) == P["gboost"].idxmax(axis=1)
    res["elo_diff"] = X["elo_diff"]
    return res.reset_index(drop=True)


def _fila(r):
    return [f"{r.Date:%d/%m/%Y}", r.HomeTeam, r.AwayTeam, f"{r.pH:.1%}", f"{r.pD:.1%}", f"{r.pA:.1%}",
            r.pick, f"{r.elo_diff:+.0f}", "sí" if r.acuerdo else "no"]


ENCABEZADO = ["Fecha", "Local", "Visita", "Local (H)", "Empate (D)", "Visita (A)",
              "Pronóstico", "Elo diff", "Modelos coinciden"]


def escribir_reporte(res, datos_hasta, hoy):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"{hoy:%Y-%m-%d}.md"
    lineas = [
        f"# Predicciones Premier League - {hoy:%d/%m/%Y}", "",
        f"Datos hasta {datos_hasta:%d/%m/%Y}. Ensamble 50/50 de regresión logística y gradient boosting, "
        "reentrenado con todo el historial desde 2000/01. Las probabilidades son estimaciones, no certezas; "
        "el desempeño histórico está en `docs/results_by_season.csv`.", "",
        "| " + " | ".join(ENCABEZADO) + " |",
        "|" + "---|" * len(ENCABEZADO),
    ]
    lineas += ["| " + " | ".join(_fila(r)) + " |" for r in res.itertuples()]
    path.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return path


def agregar_al_log(res, datos_hasta, hoy):
    nuevo = res[["Date", "HomeTeam", "AwayTeam", "pH", "pD", "pA", "pick"]].assign(
        generado=hoy, datos_hasta=datos_hasta)
    if LOG.exists():
        nuevo = pd.concat([pd.read_csv(LOG, parse_dates=["Date", "generado", "datos_hasta"]), nuevo])
    nuevo = nuevo.drop_duplicates(["Date", "HomeTeam", "AwayTeam", "datos_hasta"], keep="last")
    nuevo.to_csv(LOG, index=False)


def main():
    ap = argparse.ArgumentParser(description="Predice la próxima jornada de la Premier League")
    ap.add_argument("--days", type=int, default=7, help="ventana de días hacia adelante (default 7)")
    ap.add_argument("--file", help="CSV de fixtures local (formato football-data); evita la descarga")
    ap.add_argument("--desde", help="fecha inicial AAAA-MM-DD (default: hoy)")
    args = ap.parse_args()

    m = pd.read_parquet(CLEAN)
    hoy = pd.Timestamp.today().normalize()
    datos_hasta = m["Date"].max()
    if (hoy - datos_hasta).days > 10:
        print(f"AVISO: los datos llegan hasta {datos_hasta:%d/%m/%Y}; faltan resultados recientes y "
              "las features de forma/Elo estarán desactualizadas.", file=sys.stderr)

    path = Path(args.file) if args.file else descargar_fixtures()
    desde = pd.Timestamp(args.desde) if args.desde else hoy
    fx = un_partido_por_equipo(proximos(leer_fixtures(path), m, args.days, desde))
    if fx.empty:
        print(f"No hay partidos pendientes en los próximos {args.days} días "
              f"(fixtures leídos de {path}). Prueba con --days mayor o revisa ese archivo.")
        return

    X, P = predecir_partidos(m, fx)
    res = armar_resultado(fx, X, P)
    reporte = escribir_reporte(res, datos_hasta, hoy)
    agregar_al_log(res, datos_hasta, hoy)

    print(f"\nDatos hasta {datos_hasta:%d/%m/%Y} | {len(res)} partidos\n")
    print(pd.DataFrame([_fila(r) for r in res.itertuples()], columns=ENCABEZADO).to_string(index=False))
    print(f"\nReporte: {reporte.relative_to(ROOT)}")


if __name__ == "__main__":
    main()