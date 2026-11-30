import argparse
import sys

import pandas as pd

from features import CLEAN
from predictor import predecir_partidos
from team_names import normalize_team


def main():
    ap = argparse.ArgumentParser(description="Probabilidades H/D/A de un partido de la Premier League")
    ap.add_argument("home", help="equipo local, p. ej. 'Arsenal'")
    ap.add_argument("away", help="equipo visitante, p. ej. 'Man City'")
    args = ap.parse_args()

    m = pd.read_parquet(CLEAN)
    home, away = normalize_team(args.home), normalize_team(args.away)
    ultima = m[m["SeasonStart"] == m["SeasonStart"].max()]
    validos = set(ultima["HomeTeam"]) | set(ultima["AwayTeam"])
    for t in (home, away):
        if t not in validos:
            sys.exit(f"'{t}' no está en la última temporada. Equipos válidos:\n"
                     + ", ".join(sorted(validos)))
    if home == away:
        sys.exit("Local y visitante tienen que ser distintos.")

    fx = pd.DataFrame([dict(HomeTeam=home, AwayTeam=away, SeasonStart=int(m["SeasonStart"].max()))])
    X, P = predecir_partidos(m, fx)

    filas = {nombre: {"Local (H)": p["H"].iloc[0], "Empate (D)": p["D"].iloc[0], "Visita (A)": p["A"].iloc[0]}
             for nombre, p in P.items()}
    print(f"\n{home} (local) vs {away} (visita)  |  datos hasta {m['Date'].max():%d/%m/%Y}")
    print(f"elo_diff = {X['elo_diff'].iloc[0]:+.0f}\n")
    print(pd.DataFrame(filas).T.map(lambda v: f"{v:.1%}").to_string())


if __name__ == "__main__":
    main()