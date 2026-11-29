import numpy as np
import pandas as pd
from itertools import product
from sklearn.metrics import log_loss

from splits import walk_forward_splits
from models import get_xy, make_logreg, make_gboost, COLSETS
from metrics import LABELS, metricas

GRID_LOGREG = [dict(C=c) for c in [0.001, 0.01, 0.1, 1.0, 10.0]]
N_MAX = 600
GRID_GBOOST = [dict(max_depth=d, min_samples_leaf=msl, learning_rate=lr, l2_regularization=l2)
               for d, msl, lr, l2 in product([1, 2, 3], [30, 80, 150], [0.02, 0.05], [1.0, 10.0])]
W_GRID = np.linspace(0, 1, 11)


def elegir_logreg(grid, feats, fold, cols):
    scores = []
    for params in grid:
        ll = []
        for inner, val, _ in fold.val_folds:
            Xi, yi = get_xy(feats, inner, cols)
            Xv, yv = get_xy(feats, val, cols)
            ll.append(log_loss(yv, make_logreg(**params).fit(Xi, yi).predict_proba(Xv), labels=LABELS))
        scores.append(np.mean(ll))
    i = int(np.argmin(scores))
    return grid[i], scores[i]


def elegir_gboost(grid, feats, fold, cols):
    """Una sola corrida por configuración; el nº de iteraciones sale de la curva staged."""
    best = (np.inf, None)
    for params in grid:
        curvas = []
        for inner, val, _ in fold.val_folds:
            Xi, yi = get_xy(feats, inner, cols)
            Xv, yv = get_xy(feats, val, cols)
            m = make_gboost(max_iter=N_MAX, **params).fit(Xi, yi)
            curvas.append([log_loss(yv, p, labels=LABELS)
                           for p in m.named_steps["clf"].staged_predict_proba(Xv)])
        media = np.mean(curvas, axis=0)
        n = int(np.argmin(media)) + 1
        if media[n - 1] < best[0]:
            best = (media[n - 1], dict(params, max_iter=n))
    return best[1], best[0]


def probs_validacion(make_fn, params, feats, fold, cols):
    """Probabilidades fuera de muestra en las 3 validaciones (mismo orden para todos los modelos)."""
    Ps, ys = [], []
    for inner, val, _ in fold.val_folds:
        Xi, yi = get_xy(feats, inner, cols)
        Xv, yv = get_xy(feats, val, cols)
        Ps.append(make_fn(**params).fit(Xi, yi).predict_proba(Xv)); ys.append(yv)
    return np.vstack(Ps), pd.concat(ys)


def main():
    feats = pd.read_parquet("data/processed/features.parquet")
    filas, preds = [], []

    for f in walk_forward_splits(feats):
        _, ytr = get_xy(feats, f.train_idx)
        _, yte = get_xy(feats, f.test_idx)
        freq = ytr.value_counts(normalize=True).reindex(LABELS).to_numpy()
        P, elegidos, val_P = {"baseline": np.tile(freq, (len(yte), 1))}, {}, {}

        modelos = [("elo",    make_logreg, GRID_LOGREG, "elo",  elegir_logreg),
                   ("logreg", make_logreg, GRID_LOGREG, "full", elegir_logreg),
                   ("gboost", make_gboost, GRID_GBOOST, "full", elegir_gboost)]
        for nombre, make_fn, grid, cs, elegir in modelos:
            cols = COLSETS[cs]
            params, val_ll = elegir(grid, feats, f, cols)
            Xtr, ytr = get_xy(feats, f.train_idx, cols)
            Xte, _ = get_xy(feats, f.test_idx, cols)
            modelo = make_fn(**params).fit(Xtr, ytr)
            assert list(modelo.classes_) == LABELS
            P[nombre] = modelo.predict_proba(Xte)
            elegidos[nombre] = dict(params=str(params), val_log_loss=val_ll)
            if nombre in ("logreg", "gboost"):
                val_P[nombre], yval = probs_validacion(make_fn, params, feats, f, cols)
            print(f"{f.test_season} {nombre}: {params}")

        # Ensamble: w elegido SOLO con validación
        ll_w = [log_loss(yval, w * val_P["logreg"] + (1 - w) * val_P["gboost"], labels=LABELS)
                for w in W_GRID]
        w = float(W_GRID[int(np.argmin(ll_w))])
        P["ensemble"] = w * P["logreg"] + (1 - w) * P["gboost"]
        P["ensemble_avg"] = 0.5 * P["logreg"] + 0.5 * P["gboost"]
        elegidos["ensemble"] = dict(params=str(dict(w_logreg=w)), val_log_loss=min(ll_w))
        print(f"{f.test_season} ensemble: w_logreg={w:.1f}")

        for nombre, p in P.items():
            filas.append(dict(season=f.test_season, modelo=nombre, atipica=f.test_atypical,
                              **metricas(yte, p), **elegidos.get(nombre, {})))
            preds.append(pd.DataFrame(p, columns=[f"p_{c}" for c in LABELS], index=f.test_idx)
                         .assign(modelo=nombre, season=f.test_season, FTR=yte,
                                 elo_diff=feats.loc[f.test_idx, "elo_diff"]))

    res = pd.DataFrame(filas)
    res.to_csv("docs/results_by_season.csv", index=False)
    pd.concat(preds).to_parquet("data/processed/predictions.parquet")
    print(res.pivot(index="season", columns="modelo", values="log_loss").round(4))
    print(res.groupby("modelo")[["log_loss", "rps", "brier", "ece", "accuracy"]].mean().round(4))

if __name__ == "__main__":
    main()