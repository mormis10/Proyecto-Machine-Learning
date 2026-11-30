import pandas as pd
import pytest

from features import CLEAN
from validate import DataError, validar_matches


@pytest.fixture(scope="module")
def matches():
    return pd.read_parquet(CLEAN)


def test_datos_reales_pasan(matches):
    validar_matches(matches)


def test_detecta_duplicados(matches):
    dup = pd.concat([matches, matches.iloc[[-1]]], ignore_index=True)
    with pytest.raises(DataError):
        validar_matches(dup)


def test_detecta_ftr_inconsistente(matches):
    mal = matches.copy()
    mal.loc[len(mal) - 1, "FTR"] = "H" if mal.loc[len(mal) - 1, "FTR"] != "H" else "A"
    with pytest.raises(DataError):
        validar_matches(mal)


def test_detecta_fecha_futura(matches):
    mal = matches.copy()
    mal.loc[len(mal) - 1, "Date"] = pd.Timestamp("2100-01-01")
    with pytest.raises(DataError):
        validar_matches(mal)