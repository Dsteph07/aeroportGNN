# src/wikival.py
from __future__ import annotations
import re, json, time
from pathlib import Path
from .config import OutputPaths
import numpy as np
import pandas as pd
import requests

# ------------------------
# Réglages & cache
# ------------------------
paths = OutputPaths()                # pour accéder à cache/validation
CACHE_DIR = paths.cache_wiki
CACHE_FILE = CACHE_DIR / "population_cache.json"
API_SLEEP = 0.8  # petite pause entre appels
WIKI_LANGS = ["en", "fr"]

HEADERS = {
    "User-Agent": "AnomalyChecker/1.0 (contact: you@example.com)"
}

def _http_get(url, params=None, timeout=20):
    for _ in range(3):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception:
            time.sleep(0.8)
    raise

def internet_ok() -> bool:
    try:
        r = _http_get("https://www.wikipedia.org", timeout=10)
        return r.status_code == 200
    except Exception:
        return False

def load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            return json.load(open(CACHE_FILE, "r", encoding="utf-8"))
        except Exception:
            return {}
    return {}

def save_cache(cache: dict):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

# ------------------------
# Normalisations simples
# ------------------------
CITY_REWRITE = {
    "Xi An": "Xi'an",
    "Urumqi": "Ürümqi",
    "Sao Paulo": "São Paulo",
    "Brasilia": "Brasília",
    "Frankfurt": "Frankfurt am Main",
    "Dallas/Fort Worth": "Dallas–Fort Worth",
    "Zurich": "Zürich",
    "Medellin": "Medellín",
    "Bogota": "Bogotá",
    "St Petersburg": "Saint Petersburg",
    "St Louis": "St. Louis",
    "Minneapolis/St Paul": "Minneapolis–Saint Paul",
    "Calcutta": "Kolkata",
}

COUNTRY_REWRITE = {
    "USA": "United States",
    "UNITED_STATES": "United States",
    "UNITED KINGDOM": "United Kingdom",
    "UNITED_KINGDOM": "United Kingdom",
    "UK": "United Kingdom",
    "MARSHALL_ISLANDS": "Marshall Islands",
    "COTE_D_IVOIRE": "Ivory Coast",
    "CONGO_DEMOCRATIC_REPUBLIC": "Democratic Republic of the Congo",
    "KOREA_REPUBLIC": "South Korea",
    "KOREA_DEMOCRATIC_PEOPLES_REPUBLIC": "North Korea",
    "MÉXICO#MEXICO": "Mexico",
}

def clean_city(city: str | None) -> str | None:
    if not isinstance(city, str) or not city.strip():
        return None
    s = city.strip()
    s = (s.replace("&amp;", "&").replace("&nbsp;", " ")
           .replace("&eacute;", "é").replace("&Eacute;", "É")
           .replace("&uuml;", "ü").replace("&Uuml;", "Ü")
           .replace("&ouml;", "ö").replace("&Ouml;", "Ö")
           .replace("&auml;", "ä").replace("&Auml;", "Ä"))
    s = CITY_REWRITE.get(s, s)
    s = re.sub(r"\s+", " ", s)
    return s

def clean_country(country: str | None) -> str | None:
    if not isinstance(country, str) or not country.strip():
        return None
    c = country.strip().replace("_", " ")
    c = COUNTRY_REWRITE.get(c, c)
    c = re.sub(r"\s+", " ", c)
    return c

# ------------------------
# Wikidata / Wikipedia API
# ------------------------
def wikidata_search_entity(city, country=None, lang="en", limit=1):
    if not city:
        return None
    q = city if not country else f"{city} {country}"
    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbsearchentities",
        "search": q,
        "language": lang,
        "format": "json",
        "limit": limit,
        "type": "item",
    }
    r = _http_get(url, params=params, timeout=20)
    js = r.json()
    results = js.get("search", [])
    if results:
        item = results[0]
        return {"qid": item.get("id"), "label": item.get("label"), "lang": lang}
    return None

def wikidata_population(qid: str) -> float | None:
    url = "https://www.wikidata.org/w/api.php"
    params = {"action": "wbgetentities", "ids": qid, "format": "json", "props": "claims"}
    r = _http_get(url, params=params, timeout=20)
    js = r.json()
    claims = js.get("entities", {}).get(qid, {}).get("claims", {})
    pops = claims.get("P1082", [])
    entries = []

    def _amount(snak):
        try:
            return float(snak["datavalue"]["value"]["amount"])
        except Exception:
            return None

    def _time(snak):
        try:
            return snak["datavalue"]["value"]["time"]
        except Exception:
            return None

    for p in pops:
        mainsnak = p.get("mainsnak", {})
        amount = _amount(mainsnak)
        date = None
        for qual in p.get("qualifiers", {}).get("P585", []) or []:
            date = _time(qual)
        if amount is not None:
            entries.append((date, amount))

    if not entries:
        return None
    entries.sort(key=lambda x: (x[0] is None, x[0]))
    return entries[-1][1]

def wikipedia_search(city, country=None, lang="en"):
    q = city if not country else f"{city} ({country})"
    url = f"https://{lang}.wikipedia.org/w/api.php"
    params = {
        "action": "query", "list": "search", "srsearch": q,
        "format": "json", "srlimit": 1
    }
    r = _http_get(url, params=params, timeout=15)
    js = r.json()
    res = js.get("query", {}).get("search")
    if res:
        item = res[0]
        return {"pageid": item["pageid"], "title": item["title"], "lang": lang}
    return None

def wikipedia_pageprops(pageid, lang="en"):
    url = f"https://{lang}.wikipedia.org/w/api.php"
    params = {"action": "query", "prop": "pageprops", "pageids": pageid, "format": "json"}
    r = _http_get(url, params=params, timeout=15)
    js = r.json()
    pages = js.get("query", {}).get("pages", {})
    meta = pages.get(str(pageid), {}).get("pageprops", {})
    qid = meta.get("wikibase_item")
    return qid

# ------------------------
# Résolution population
# ------------------------
def resolve_population(city_raw: str | None, country_raw: str | None, cache: dict | None = None) -> dict:
    """
    Retourne: {city, country, lang, title, pageid, qid, population}
    """
    if cache is None:
        cache = {}

    key = f"{city_raw}|{country_raw}"
    if key in cache:
        return cache[key]

    city = clean_city(city_raw)
    country = clean_country(country_raw) if country_raw is not None else None
    result = {"city": city, "country": country, "lang": None, "title": None,
              "pageid": None, "qid": None, "population": None}

    # Wikidata direct
    for lang in WIKI_LANGS:
        try:
            s = wikidata_search_entity(city, country, lang=lang)
            if s and s.get("qid"):
                qid = s["qid"]
                pop = wikidata_population(qid)
                if pop is not None:
                    result.update({"lang": lang, "title": s.get("label"), "qid": qid, "population": pop})
                    cache[key] = result; save_cache(cache)
                    time.sleep(API_SLEEP)
                    return result
        except Exception:
            time.sleep(API_SLEEP)
            continue

    # Fallback Wikipedia → QID → population
    for lang in WIKI_LANGS:
        try:
            s = wikipedia_search(city, country, lang=lang)
            if not s:
                time.sleep(API_SLEEP); continue
            qid = wikipedia_pageprops(s["pageid"], lang=lang)
            if not qid:
                time.sleep(API_SLEEP); continue
            pop = wikidata_population(qid)
            if pop is not None:
                result.update({"lang": lang, "title": s["title"], "pageid": s["pageid"], "qid": qid, "population": pop})
                cache[key] = result; save_cache(cache)
                time.sleep(API_SLEEP)
                return result
        except Exception:
            time.sleep(API_SLEEP)
            continue

    cache[key] = result; save_cache(cache)
    return result

# ------------------------
# Construction du CSV de référence
# ------------------------
def _harmonize_cols(df: pd.DataFrame) -> pd.DataFrame:
    colmap = {}
    for c in df.columns:
        lc = c.lower()
        if lc in ("node_id","id","node","index"): colmap[c] = "node_id"
        if lc in ("city_name","city","ville"):    colmap[c] = "city_name"
        if lc in ("country","pays"):              colmap[c] = "country"
        if "pop" in lc and "wikidata" not in lc and "dataset" not in lc and "true" not in lc:
            colmap[c] = "population"
        if lc in ("y_true","population_true"):
            colmap[c] = "population"
        if lc in ("lon","longitude"):             colmap[c] = "lon"
        if lc in ("lat","latitude"):              colmap[c] = "lat"

    out = df.rename(columns=colmap).copy()

    def _coalesce_numeric(out: pd.DataFrame, name: str):
        """Fusionne d'éventuels doublons de colonnes 'name' en une seule série numérique."""
        if name not in out.columns:
            return
        cols = [c for c in out.columns if c == name]
        if len(cols) == 1:
            out[name] = pd.to_numeric(out[name], errors="coerce")
            return
        block = out.loc[:, cols]
        block = block.apply(pd.to_numeric, errors="coerce")
        merged = block.bfill(axis=1).iloc[:, 0]
        out.drop(columns=cols, inplace=True)
        out[name] = merged

    # coalesce + conversion pour les colonnes sensibles
    for name in ["population", "lon", "lat"]:
        if name in out.columns:
            _coalesce_numeric(out, name)

    return out

def build_reference_from_candidates(
    csv_paths: Iterable[Path],
    k: int = 25,
    abs_thresh: float = 5e5,
    rel_thresh: float = 0.30,
    out_path: Path | None = None
) -> Path:
    """
    Prend plusieurs CSV d'anomalies (top-k par méthode), fait l'union des candidats,
    résout population Wikidata, et marque anomaly_confirmed selon seuils.
    Sauvegarde le CSV de référence 'out_path' 
    et le retourne.
    """
    # Choisir chemin par défaut si non fourni
    if out_path is None:
        out_path = paths.reference_csv()

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) Union des candidats
    frames = []
    for p in csv_paths:
        p = Path(p)
        if not p.exists():
            print(f"⚠️ Fichier introuvable : {p}")
            continue
        df = pd.read_csv(p)
        df = _harmonize_cols(df).head(k)
        frames.append(df)

    if not frames:
        raise FileNotFoundError("Aucun CSV d'anomalies lisible parmi les chemins fournis.")
    cand = pd.concat(frames, ignore_index=True)

    # Dédoublonnage par node_id ou (ville, pays)
    if "node_id" in cand.columns:
        cand = cand.drop_duplicates(subset=["node_id"])
    elif {"city_name", "country"}.issubset(cand.columns):
        cand["__key__"] = cand["city_name"].astype(str) + "|" + cand["country"].astype(str)
        cand = cand.drop_duplicates(subset=["__key__"])
        cand = cand.drop(columns=["__key__"])
    cand = cand.reset_index(drop=True)

    # 2) Résolution Wikidata
    cache = load_cache()
    rows = []
    for _, r in cand.iterrows():
        city = r.get("city_name")
        country = r.get("country")
        res = {"lang": None, "title": None, "qid": None, "population": None}
        try:
            if internet_ok():
                res = resolve_population(city, country, cache=cache)
        except Exception as e:
            print(f"⚠️ Erreur Wikidata pour {city}, {country}: {e}")

        rows.append({
            "node_id": r.get("node_id"),
            "city_name": city,
            "country": country,
            "population_dataset": r.get("population"),
            "wiki_lang": res.get("lang"),
            "wiki_title": res.get("title"),
            "wikidata_qid": res.get("qid"),
            "population_wikidata": res.get("population"),
        })

    ref = pd.DataFrame(rows)

    # 3) Écarts et confirmation
    ref["population_wikidata"] = pd.to_numeric(ref["population_wikidata"], errors="coerce")
    ref["population_dataset"] = pd.to_numeric(ref["population_dataset"], errors="coerce")

    ref["abs_diff_ref"] = (ref["population_dataset"] - ref["population_wikidata"]).abs()
    ref["rel_diff_ref"] = ref["abs_diff_ref"] / ref["population_wikidata"].replace(0, np.nan)

    ref["anomaly_confirmed"] = (
        ((ref["abs_diff_ref"] >= abs_thresh) | (ref["rel_diff_ref"] >= rel_thresh))
        & ref["population_wikidata"].notna()
    )

    ref.to_csv(out_path, index=False)
    print(f"✅ Référence sauvegardée → {out_path}")
    return out_path


def _harmonize_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie et homogénéise les colonnes pour fusionner les CSV d’anomalies."""
    out = df.copy()
    for c in ["population", "y_true", "y_pred"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in ["city_name", "country", "node_id"]:
        if c not in out.columns:
            out[c] = np.nan
    return out
