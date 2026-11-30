import make_manifest
from concat_seasons import build_matches
from features import CLEAN, OUT, build_features
from validate import validar_matches


def preparar():
    matches = build_matches()
    validar_matches(matches)
    feats = build_features(matches)
    return matches, feats


def publicar(matches, feats, urls=None):
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(CLEAN, index=False)
    feats.to_parquet(OUT)
    make_manifest.main(urls=urls)