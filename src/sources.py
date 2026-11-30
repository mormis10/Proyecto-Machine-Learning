import urllib.request
from datetime import date

FOOTBALL_DATA = "https://www.football-data.co.uk"
FIXTURES_URL = f"{FOOTBALL_DATA}/fixtures.csv"


def http_get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def codigo_temporada(hoy=None):
    """Código football-data de la temporada en curso: agosto 2026 - julio 2027 -> '2627'."""
    hoy = hoy or date.today()
    s = hoy.year if hoy.month >= 7 else hoy.year - 1
    return f"{s % 100:02d}{(s + 1) % 100:02d}"


def url_temporada(codigo):
    return f"{FOOTBALL_DATA}/mmz4281/{codigo}/E0.csv"