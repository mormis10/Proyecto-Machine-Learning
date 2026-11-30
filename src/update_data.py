import argparse
import sys

import pipeline
from features import ROOT
from sources import codigo_temporada, http_get, url_temporada
from validate import validar_csv_crudo

RAW = ROOT / "data/raw"


def escribir_atomico(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def restaurar(path, contenido):
    if contenido is None:
        path.unlink(missing_ok=True)
    else:
        escribir_atomico(path, contenido)


def main():
    ap = argparse.ArgumentParser(description="Actualiza datos de la temporada en curso y regenera el pipeline")
    ap.add_argument("--season", help="código de temporada, p. ej. 2627 (default: la actual)")
    ap.add_argument("--force", action="store_true", help="regenerar aunque el CSV no cambie")
    args = ap.parse_args()

    codigo = args.season or codigo_temporada()
    destino = RAW / f"season-{codigo}.csv"
    url = url_temporada(codigo)

    try:
        nuevo = http_get(url)
        n_nuevo = validar_csv_crudo(nuevo)
    except Exception as e:
        sys.exit(f"No pude obtener un CSV válido de {url}: {e}\nNo se modificó nada.")

    viejo = destino.read_bytes() if destino.exists() else None
    n_viejo = validar_csv_crudo(viejo) if viejo else 0
    if n_nuevo < n_viejo:
        sys.exit(f"El CSV descargado tiene {n_nuevo} partidos y el local {n_viejo}. "
                 "Se aborta para no perder datos; no se modificó nada.")

    if viejo == nuevo and not args.force:
        print(f"{destino.name}: sin cambios ({n_viejo} partidos). Datos ya al día.")
        return

    escribir_atomico(destino, nuevo)
    try:
        matches, feats = pipeline.preparar()
    except Exception as e:
        restaurar(destino, viejo)
        sys.exit("Los datos nuevos no pasaron la validación; se restauró el CSV anterior.\n"
                 f"{type(e).__name__}: {e}")
    pipeline.publicar(matches, feats, urls={destino.name: url})
    print(f"{destino.name}: {n_viejo} -> {n_nuevo} partidos. Datos hasta "
          f"{matches['Date'].max():%d/%m/%Y} ({len(feats)} partidos en features).")


if __name__ == "__main__":
    main()