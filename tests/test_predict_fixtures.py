import numpy as np
import pandas as pd

from features import CLEAN, MODEL_COLS, build_features
from predictor import agregar_partidos


def test_features_de_un_fixture_igual_a_las_del_partido_real():
    m = pd.read_parquet(CLEAN)
    corte = len(m) - 40
    cola = m.iloc[corte:]

    vistos, keep = set(), []
    for h, a in zip(cola["HomeTeam"], cola["AwayTeam"]):
        keep.append(h not in vistos and a not in vistos)
        vistos |= {h, a}
    fx = cola[keep]
    assert len(fx) >= 3

    esperado = build_features(m).loc[fx.index, MODEL_COLS]
    parcial = build_features(agregar_partidos(m.iloc[:corte], fx.reset_index(drop=True)))
    obtenido = parcial.loc[parcial.index >= corte, MODEL_COLS]

    np.testing.assert_allclose(obtenido.to_numpy(), esperado.to_numpy(), atol=1e-9)