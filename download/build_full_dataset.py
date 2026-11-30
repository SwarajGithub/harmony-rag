import os
import json
import time
import hashlib
import warnings
import certifi
import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from sources_config import ECFR_PARTS, EURLEX_DOCS, STATE_TOPICS, STATE_CODES

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

OPENSTATES_API_KEY = os.getenv("OPENSTATES_API_KEY", "")
CACHE_DIR = "raw_cache"
OUTPUT_FILE = "dataset/regulatory_clusters.json"


def create_session() -> requests.Session:
    session = requests.Session()
    session.verify = certifi.where()
    retries = Retry(total=3, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504))
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "ScopeGraphRAG-DatasetBuilder/3.0"})
    return session


SESSION = create_session()


def cached_get(url: str, params: dict = None, headers: dict = None, ext: str = "txt") -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    key_raw = json.dumps({"url": url, "params": params, "headers": headers}, sort_keys=True)
    cache_path = os.path.join(CACHE_DIR, f"{hashlib.sha256(key_raw.encode()).hexdigest()[:20]}.{ext}")

    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = f.read()
            if cached.strip():
                return cached

    resp = SESSION.get(url, params=params, headers=headers, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code} for {resp.url}")

    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(resp.text)
    time.sleep(0.4)
    return resp.text


def make_chunk(cid: str, api: str, cite: str, geo: str, start: str, end, role: str, text: str) -> dict:
    return {
        "chunk_id": cid,
        "api_origin": api,
        "citation": cite,
        "anchors": {"geo_scope": geo, "effective_start": start, "effective_end": end, "role_scope": role},
        "text": text[:3500],
    }


def fetch_ecfr_part_sections(title: int, part: str, date_str: str) -> dict:
    url = "".join(("https://", "www.ecfr.gov", f"/api/versioner/v1/full/{date_str}/title-{title}.xml"))
    soup = BeautifulSoup(cached_get(url, params={"part": part}, ext="xml"), "lxml")
    sections = {}
    for div in soup.find_all(("div8", "DIV8")):
        sec_num = div.get("n") or div.get("N") or ""
        head_tag = div.find(("head", "HEAD"))
        heading = head_tag.get_text(" ", strip=True) if head_tag else f"Sec {sec_num}"
        text = div.get_text("\n", strip=True)
        if sec_num and "Reserved" not in heading and len(text) >= 200:
            sections[sec_num] = {"section": sec_num, "heading": heading, "text": text}
    return sections


def fetch_eurlex_articles(celex_id: str, reg_name: str, articles: tuple) -> list:
    url = "".join(("https://", "publications.europa.eu", f"/resource/celex/{celex_id}"))
    headers = {"Accept": "application/xhtml+xml, text/html", "Accept-Language": "eng"}
    soup = BeautifulSoup(cached_get(url, headers=headers, ext="html"), "lxml")
    blocks = [t.get_text(" ", strip=True) for t in soup.find_all(("p", "div")) if len(t.get_text(strip=True)) > 40]
    extracted = []
    for art in articles:
        matched, capture = [], False
        for blk in blocks:
            if blk.startswith(art) or f" {art} " in f" {blk[:40]} ":
                capture = True
            elif capture and blk.startswith("Article ") and not blk.startswith(art):
                break
            if capture and blk not in matched:
                matched.append(blk)
            if sum(len(x) for x in matched) > 2200:
                break
        joined = "\n".join(matched)
        if len(joined) >= 180:
            extracted.append({"article": art, "citation": f"{reg_name} ({celex_id}) - {art}", "text": joined})
    return extracted


def fetch_openstates_topic(jurisdiction: str, query: str) -> list:
    if not OPENSTATES_API_KEY:
        return []
    url = "".join(("https://", "v3.openstates.org", "/bills"))
    params = {"jurisdiction": jurisdiction, "q": query, "sort": "latest_action_desc", "include": ("abstracts",), "per_page": 3}
    data = json.loads(cached_get(url, params=params, headers={"X-API-KEY": OPENSTATES_API_KEY}, ext="json"))
    out = []
    for bill in data.get("results", ()):
        abstracts = [a.get("abstract", "") for a in bill.get("abstracts", ()) if a.get("abstract")]
        body = f"{bill.get('identifier')} ({jurisdiction}): {bill.get('title', '')}\n" + "\n".join(abstracts)
        if len(body.strip()) >= 120:
            out.append({
                "bill_id": bill.get("identifier", "BILL").replace(" ", ""),
                "session": str(bill.get("session", "2025")),
                "citation": f"{jurisdiction} {bill.get('identifier')} ({bill.get('session')})",
                "geo_scope": STATE_CODES[jurisdiction],
                "date": (bill.get("latest_action_date") or "2025-01-01")[:10],
                "text": body,
            })
    return out


def build_dataset():
    clusters, cid_num, us_pool = [], 1, []

    print("Phase 1: Fetching eCFR Bulk Parts (2019 vs 2025)")
    for title, part, domain in ECFR_PARTS:
        try:
            s19 = fetch_ecfr_part_sections(title, part, "2019-06-01")
            s25 = fetch_ecfr_part_sections(title, part, "2025-06-01")
        except Exception as exc:
            print(f"  WARN Title {title} Part {part}: {exc}")
            continue

        common = sorted(set(s19.keys()) & set(s25.keys()))
        print(f"  Title {title} Part {part}: {len(common)} sections")
        for k in common[:4]:
            us_pool.append((title, domain, s25[k]))

        for i in range(0, min(len(common) - 1, 12), 2):
            k1, k2 = common[i], common[i + 1]
            cid = f"REG-{cid_num:03d}"
            c1 = make_chunk(f"{cid}-US19-{k1}", "eCFR", f"{title} CFR Sec {k1} (2019)", "US-Federal", "2018-01-01", "2022-12-31", s19[k1]["heading"][:55], s19[k1]["text"])
            c2 = make_chunk(f"{cid}-US25-{k1}", "eCFR", f"{title} CFR Sec {k1} (2025)", "US-Federal", "2023-01-01", None, s25[k1]["heading"][:55], s25[k1]["text"])
            c3 = make_chunk(f"{cid}-US25-{k2}", "eCFR", f"{title} CFR Sec {k2} (2025)", "US-Federal", "2023-01-01", None, s25[k2]["heading"][:55], s25[k2]["text"])
            clusters.append({"cluster_id": cid, "domain": domain, "topic_entity": s25[k1]["heading"][:120], "conflict_axes": ["time", "role"], "chunks": [c1, c2, c3]})
            cid_num += 1

    print("\nPhase 2: Fetching EUR-Lex Multi-Article Regulations")
    eu_idx = 0
    for domain, celex, reg_name, articles in EURLEX_DOCS:
        try:
            arts = fetch_eurlex_articles(celex, reg_name, articles)
            print(f"  {reg_name}: {len(arts)} articles")
        except Exception as exc:
            print(f"  WARN {celex}: {exc}")
            continue

        for art in arts:
            if not us_pool:
                break
            us_t, us_dom, us_sec = us_pool[eu_idx % len(us_pool)]
            eu_idx += 1
            cid = f"REG-{cid_num:03d}"
            c_eu = make_chunk(f"{cid}-EU-{celex}", "EUR-Lex", art["citation"], "EU", "2022-01-01", None, "EU Regulated Entity", art["text"])
            c_us = make_chunk(f"{cid}-US-{us_sec['section']}", "eCFR", f"{us_t} CFR Sec {us_sec['section']} (2025)", "US-Federal", "2023-01-01", None, us_sec["heading"][:55], us_sec["text"])
            clusters.append({"cluster_id": cid, "domain": domain, "topic_entity": f"{reg_name} {art['article']} vs US {us_dom}", "conflict_axes": ["geo", "role"], "chunks": [c_eu, c_us]})
            cid_num += 1

    if OPENSTATES_API_KEY:
        print("\nPhase 3: Fetching OpenStates Multi-State Legislation")
        for domain, query, states in STATE_TOPICS:
            cid = f"REG-{cid_num:03d}"
            st_chunks = []
            for st in states:
                try:
                    for b in fetch_openstates_topic(st, query):
                        st_chunks.append(make_chunk(f"{cid}-{b['geo_scope']}-{b['bill_id']}", "OpenStates", b["citation"], b["geo_scope"], b["date"], None, f"{st} Business", b["text"]))
                except Exception as exc:
                    print(f"  WARN {st} ({query}): {exc}")
            if len(st_chunks) >= 2:
                clusters.append({"cluster_id": cid, "domain": domain, "topic_entity": f"State Divergence: {query.title()}", "conflict_axes": ["geo"], "chunks": st_chunks})
                cid_num += 1

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(clusters, f, indent=2, ensure_ascii=False)

    total_docs = sum(len(c["chunks"]) for c in clusters)
    print(f"\nDONE! Built {len(clusters)} clusters ({total_docs} total documents) -> {OUTPUT_FILE}")


if __name__ == "__main__":
    build_dataset()
