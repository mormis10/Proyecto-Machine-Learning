import numpy as np
import pandas as pd

from features import ROOT

N_BOOT = 10_000
PARES = [("gboost", "logreg"), ("ensemble", "logreg"), ("ensemble", "gboost")]

def logloss_por_partido(preds):
    """-log(probabilidad que el modelo le dio al resultado real), un valor por fila."""
    real = preds["FTR"].map({"A": 0, "D": 1, "H": 2}).to_numpy()
    P = preds[["p_A", "p_D", "p_H"]].to_numpy()
    p_real = P[np.arange(len(P)), real]
    return preds.assign(ll=-np.log(p_real))

def bootstrap_diff(d, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    medias = d[idx].mean(axis=1)
    lo, hi = np.percentile(medias, [2.5, 97.5])
    return dict(n=len(d), diff=d.mean(), ic_bajo=lo, ic_alto=hi,
                frac_a_mejor=(medias < 0).mean())


def main():
    preds = logloss_por_partido(pd.read_parquet(ROOT / "data/processed/predictions.parquet"))
    ll = preds.pivot_table(index=preds.index, columns="modelo", values="ll")
    ll["season"] = preds.groupby(level=0)["season"].first()

    filas = []
    for a, b in PARES:
        d = ll[a] - ll[b]
        for s, g in ll.assign(d=d).groupby("season"):
            filas.append(dict(a=a, b=b, season=s, **bootstrap_diff(g["d"].to_numpy())))
        filas.append(dict(a=a, b=b, season="total", **bootstrap_diff(d.to_numpy())))

    res = pd.DataFrame(filas)
    res.to_csv(ROOT / "docs/significance.csv", index=False)
    print(res[res["season"] == "total"].round(4).to_string(index=False))

if __name__ == "__main__":
    main()
