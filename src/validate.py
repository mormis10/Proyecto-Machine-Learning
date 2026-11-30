import io

import numpy as np
import pandas as pd

CSV_REQUIRED = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
CORE = CSV_REQUIRED
PARTIDOS_TEMPORADA = {1993: 462, 1994: 462}   # 22 equipos; el resto de temporadas: 380
EQUIPOS_TEMPORADA = {1993: 22, 1994: 22}      # el resto: 20


class DataError(ValueError):
    pass


def _exigir(cond, msg):
    if not cond:
        raise DataError(msg)


def validar_csv_crudo(data):
    """Chequeo ligero de los bytes descargados. Devuelve el nº de partidos."""
    df = pd.read_csv(io.BytesIO(data), encoding="latin-1")
    faltan = [c for c in CSV_REQUIRED if c not in df.columns]
    _exigir(not faltan, f"al CSV le faltan columnas: {faltan}")
    return len(df.dropna(subset=["Date", "HomeTeam", "AwayTeam"]))


def validar_matches(m, hoy=None):
    """Chequeos de sanidad sobre matches_clean (en memoria o leído del parquet)."""
    hoy = hoy or pd.Timestamp.today().normalize()

    _exigir(m.index.equals(pd.RangeIndex(len(m))), "el índice no es 0..n-1 (es el match_id)")
    nulos = m[CORE].isna().sum()
    _exigir(nulos.sum() == 0, f"nulos en columnas base: {nulos[nulos > 0].to_dict()}")
    _exigir(m["Date"].is_monotonic_increasing, "partidos no ordenados por fecha")
    _exigir(m["Date"].max() <= hoy + pd.Timedelta(days=1),
            f"hay fechas en el futuro (máxima: {m['Date'].max():%Y-%m-%d}); ¿fechas mal parseadas?")
    _exigir((m["HomeTeam"] != m["AwayTeam"]).all(), "hay un equipo jugando contra sí mismo")
    _exigir((m[["FTHG", "FTAG"]] >= 0).all().all(), "goles negativos")

    esperado = np.select([m["FTHG"] > m["FTAG"], m["FTHG"] == m["FTAG"]], ["H", "D"], "A")
    mal = m.index[m["FTR"].to_numpy() != esperado]
    _exigir(len(mal) == 0, f"FTR no coincide con los goles en {len(mal)} partidos (p. ej. filas {list(mal[:3])})")

    dup = m.duplicated(["SeasonStart", "HomeTeam", "AwayTeam"])
    _exigir(not dup.any(), f"{dup.sum()} partidos duplicados (misma temporada, local y visita)")

    ultima = m["SeasonStart"].max()
    for s, g in m.groupby("SeasonStart"):
        fuera = g[(g["Date"] < pd.Timestamp(s, 7, 1)) | (g["Date"] > pd.Timestamp(s + 1, 8, 31))]
        _exigir(fuera.empty, f"{s}/{s + 1}: {len(fuera)} partidos con fecha fuera de la temporada")

        n_esp = PARTIDOS_TEMPORADA.get(s, 380)
        if s < ultima:
            _exigir(len(g) == n_esp, f"{s}/{s + 1}: {len(g)} partidos, se esperaban {n_esp}")
        else:
            _exigir(len(g) <= n_esp, f"{s}/{s + 1}: {len(g)} partidos, más de los {n_esp} posibles")

        equipos = set(g["HomeTeam"]) | set(g["AwayTeam"])
        max_eq = EQUIPOS_TEMPORADA.get(s, 20)
        _exigir(len(equipos) <= max_eq,
                f"{s}/{s + 1}: {len(equipos)} equipos (máximo {max_eq}); ¿nombres sin normalizar?")