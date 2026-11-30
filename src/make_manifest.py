import csv
import hashlib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
MANIFEST = RAW / "MANIFEST.csv"
BASE_URL = "https://datahub.io/football/english-premier-league"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _leer_previo():
    if not MANIFEST.exists():
        return {}
    with open(MANIFEST, newline="") as f:
        return {r["archivo"]: r for r in csv.DictReader(f)}


def main(urls=None):
    """Regenera MANIFEST.csv."""
    urls = urls or {}
    hoy = date.today().isoformat()
    previo = _leer_previo()

    filas = []
    for p in sorted(RAW.glob("season-*.csv")):
        sha = sha256(p)
        old = previo.get(p.name)
        if old and old["sha256"] == sha:
            url, fecha = old["url"], old["fecha_descarga"]
        else:
            url = urls.get(p.name) or (old["url"] if old else f"{BASE_URL}/{p.name}")
            fecha = hoy
        with open(p, encoding="latin-1") as fh:
            n = sum(1 for _ in fh) - 1
        filas.append([p.name, url, fecha, sha, n])

    with open(MANIFEST, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["archivo", "url", "fecha_descarga", "sha256", "filas"])
        w.writerows(filas)


if __name__ == "__main__":
    main()