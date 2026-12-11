"""Download each company's latest 10-K and the matching XBRL ground-truth figures from SEC EDGAR."""
import json
import re
import time
from html import unescape
from pathlib import Path

import requests

UA = {"User-Agent": "sec-filings-rag student-project contact@example.org"}
DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)

# XBRL concepts tried in order for each question type.
CONCEPTS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "net_income": ["NetIncomeLoss"],
    "total_assets": ["Assets"],
}


def _get(url, as_json=False):
    r = requests.get(url, headers=UA, timeout=60)
    r.raise_for_status()
    time.sleep(0.12)  # SEC fair-access limit is 10 requests/sec
    return r.json() if as_json else r.text


def cik_map():
    p = DATA / "company_tickers.json"
    if not p.exists():
        p.write_text(json.dumps(_get("https://www.sec.gov/files/company_tickers.json", True)))
    return {v["ticker"]: (f"{int(v['cik_str']):010d}", v["title"]) for v in json.loads(p.read_text()).values()}


def html_to_text(h):
    h = re.sub(r"(?is)<(script|style).*?</\1>", " ", h)
    h = re.sub(r"(?is)<ix:header>.*?</ix:header>", " ", h)
    h = re.sub(r"(?i)</(p|div|tr|li|h\d)>", "\n", h)
    h = re.sub(r"(?i)</t[dh]>", " | ", h)
    t = unescape(re.sub(r"<[^>]+>", " ", h)).replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"(\s*\|\s*)+", " | ", t)
    return re.sub(r"\n\s*\n+", "\n", t).strip()


def latest_10k(ticker):
    cik, name = cik_map()[ticker]
    sub = _get(f"https://data.sec.gov/submissions/CIK{cik}.json", True)["filings"]["recent"]
    for i, form in enumerate(sub["form"]):
        if form == "10-K":
            return {"ticker": ticker, "name": name, "cik": cik, "filed": sub["filingDate"][i],
                    "accession": sub["accessionNumber"][i], "doc": sub["primaryDocument"][i],
                    "period": sub["reportDate"][i]}
    raise LookupError(f"no 10-K for {ticker}")


def ground_truth(meta):
    """Figures tagged in this exact filing for its own fiscal year end."""
    facts = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{meta['cik']}.json", True)["facts"].get("us-gaap", {})
    out = {}
    for q, concepts in CONCEPTS.items():
        for c in concepts:
            rows = [u for u in facts.get(c, {}).get("units", {}).get("USD", [])
                    if u.get("accn") == meta["accession"] and u.get("end") == meta["period"]]
            if q != "total_assets":  # flows: keep annual durations only
                rows = [u for u in rows if "start" in u and
                        330 <= (_days(u["end"]) - _days(u["start"])) <= 380]
            if rows:
                out[q] = {"value": rows[0]["val"], "concept": c}
                break
    return out


def _days(d):
    y, m, dd = map(int, d.split("-"))
    import datetime
    return datetime.date(y, m, dd).toordinal()


def fetch(ticker):
    cache = DATA / f"{ticker}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    meta = latest_10k(ticker)
    acc = meta["accession"].replace("-", "")
    html = _get(f"https://www.sec.gov/Archives/edgar/data/{int(meta['cik'])}/{acc}/{meta['doc']}")
    meta["text"] = html_to_text(html)
    meta["truth"] = ground_truth(meta)
    cache.write_text(json.dumps(meta))
    return meta
