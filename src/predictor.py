import ast

import pandas as pd

from features import ROOT, MODEL_COLS, build_features
from models import make_logreg, make_gboost

RESULTS = ROOT / "docs/results_by_season.csv"


def agregar_partidos(m, fx):
    fx = fx.reset_index(drop=True)
    ultimo = m.iloc[-1]
    filas = pd.DataFrame(dict(
        Season=fx["SeasonStart"].map(lambda s: f"{s}/{str(s + 1)[2:]}"),
        SeasonStart=fx["SeasonStart"],
        Date=ultimo["Date"] + pd.Timedelta(days=1),
        HomeTeam=fx["HomeTeam"], AwayTeam=fx["AwayTeam"],
        FTHG=0, FTAG=0, FTR="D",
    ))
    return pd.concat([m, filas], ignore_index=True)


def params_ultimo_fold():
    res = pd.read_csv(RESULTS)
    ultima = res[res["season"] == res["season"].max()].set_index("modelo")
    return {k: ast.literal_eval(ultima.loc[k, "params"]) for k in ["logreg", "gboost"]}


def entrenar_y_predecir(train, X):
    params = params_ultimo_fold()
    P = {}
    for nombre, make_fn in [("logreg", make_logreg), ("gboost", make_gboost)]:
        modelo = make_fn(**params[nombre]).fit(train[MODEL_COLS], train["FTR"])
        P[nombre] = pd.DataFrame(modelo.predict_proba(X), columns=modelo.classes_, index=X.index)[["A", "D", "H"]]
    P["ensemble"] = 0.5 * P["logreg"] + 0.5 * P["gboost"]
    return P


def predecir_partidos(m, fx):
    feats = build_features(agregar_partidos(m, fx))
    n = len(m)
    X = feats.loc[feats.index >= n, MODEL_COLS]
    assert len(X) == len(fx), f"se perdieron partidos al construir features: {len(X)} de {len(fx)}"
    train = feats.loc[feats.index < n]
    return X, entrenar_y_predecir(train, X)