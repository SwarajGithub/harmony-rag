import json
import time
import certifi
import requests

SESSION = requests.Session()
SESSION.verify = certifi.where()
SESSION.headers.update({"User-Agent": "ScopeGraphRAG-ManifestBuilder/2.0"})

# 25 Major EU Regulations & Directives with distinct article keywords
EURLEX_CATALOG = [
    ("Data Privacy", "GDPR Data Breach Notification", "32016R0679", "Article 33"),
    ("Data Privacy", "GDPR Right to Erasure", "32016R0679", "Article 17"),
    ("Data Privacy", "GDPR Data Protection Officer", "32016R0679", "Article 37"),
    ("Data Privacy", "GDPR International Data Transfers", "32016R0679", "Article 44"),
    ("AI & Digital", "EU AI Act Prohibited AI Practices", "32024R1689", "Article 5"),
    ("AI & Digital", "EU AI Act High-Risk Classification", "32024R1689", "Article 6"),
    ("AI & Digital", "EU AI Act Transparency Obligations", "32024R1689", "Article 50"),
    ("AI & Digital", "EU AI Act General-Purpose AI Models", "32024R1689", "Article 53"),
    ("AI & Digital", "Digital Services Act Content Moderation", "32022R2065", "Article 14"),
    ("AI & Digital", "Digital Services Act Recommender Transparency", "32022R2065", "Article 27"),
    ("AI & Digital", "Digital Markets Act Gatekeeper Duties", "32022R1925", "Article 5"),
    ("AI & Digital", "EU Data Act IoT Data Sharing", "32023R2854", "Article 4"),
    ("Cybersecurity", "DORA ICT Risk Management Framework", "32022R2554", "Article 6"),
    ("Cybersecurity", "DORA Major ICT Incident Reporting", "32022R2554", "Article 19"),
    ("Cybersecurity", "NIS2 Cybersecurity Incident Reporting", "32022L2555", "Article 23"),
    ("Finance & Crypto", "MiCA Crypto-Asset White Paper Rules", "32023R1114", "Article 6"),
    ("Finance & Crypto", "MiCA Asset-Referenced Token Reserves", "32023R1114", "Article 36"),
    ("Finance & Crypto", "PSD2 Strong Customer Authentication", "32015L2366", "Article 97"),
    ("Finance & Crypto", "AML Customer Due Diligence", "32015L0849", "Article 13"),
    ("Environment", "CBAM Carbon Border Reporting", "32023R0956", "Article 6"),
    ("Environment", "CSRD Sustainability Reporting Standards", "32022L2464", "Article 29b"),
    ("Environment", "EU Batteries Carbon Footprint Rules", "32023R1542", "Article 7"),
    ("Healthcare", "EU Medical Device Post-Market Surveillance", "32017R0745", "Article 83"),
    ("Healthcare", "EU Clinical Trials Informed Consent", "32014R0536", "Article 29"),
    ("Consumer Safety", "EU General Product Safety Recall Rules", "32023R0988", "Article 35")
]

OPENSTATES_QUERIES = [
    ("Data Privacy", "data breach notification", ["California", "Texas", "New York"]),
    ("Data Privacy", "consumer data privacy deletion", ["Virginia", "Colorado", "Illinois"]),
    ("AI & Digital", "artificial intelligence high risk", ["Colorado", "California", "Illinois"]),
    ("AI & Digital", "social media minor age verification", ["Florida", "Texas", "California"]),
    ("Labor & Employment", "minimum wage overtime exempt", ["New York", "California", "Washington"]),
    ("Labor & Employment", "paid sick family leave", ["Massachusetts", "Illinois", "Colorado"]),
    ("Environment", "greenhouse gas emissions disclosure", ["California", "New York", "Washington"]),
    ("Healthcare", "health data privacy reproductive", ["Washington", "California", "New York"])
]

STATE_CODES = {
    "California": "US-CA", "Texas": "US-TX", "New York": "US-NY", "Florida": "US-FL",
    "Illinois": "US-IL", "Colorado": "US-CO", "Washington": "US-WA",
    "Massachusetts": "US-MA", "Virginia": "US-VA", "New Jersey": "US-NJ"
}


def discover_real_ecfr_sections(title: int, date_str: str = "2025-01-01", max_sections: int = 35) -> list[tuple[str, str, str]]:
    """Walks the official eCFR structure JSON and returns verified (part, section, title_label) tuples."""
    url = "".join(["https://", "www.ecfr.gov", f"/api/versioner/v1/structure/{date_str}/title-{title}.json"])
    resp = SESSION.get(url, timeout=30)
    resp.raise_for_status()
    tree = resp.json()

    sections = []

    def traverse(node, active_part=""):
        if len(sections) >= max_sections:
            return
        node_type = node.get("type", "")
        ident = str(node.get("identifier", "")).strip()
        label = (node.get("label_description") or node.get("label") or "").strip()

        if node_type == "part" and ident:
            active_part = ident
        elif node_type == "section" and active_part and ident and "[Reserved]" not in label:
            sections.append((active_part, ident, label))

        for child in node.get("children", []):
            traverse(child, active_part)

    traverse(tree)
    return sections


def build_large_manifest() -> list[dict]:
    manifest = []
    cluster_num = 1

    # 1. Discover verified sections across 7 major US Federal CFR Titles (~175 sections -> ~85 clusters)
    cfr_titles = [
        (12, "Banking & Consumer Finance"),
        (16, "FTC Trade & Privacy"),
        (17, "SEC Financial Markets"),
        (21, "FDA Food & Drugs"),
        (29, "Labor & OSHA Safety"),
        (40, "EPA Environment"),
        (45, "HHS Health & HIPAA")
    ]

    all_cfr_pairs = []
    for title_num, domain in cfr_titles:
        print(f"Discovering eCFR Title {title_num} ({domain})...")
        try:
            secs = discover_real_ecfr_sections(title_num, date_str="2025-01-01", max_sections=26)
            print(f"  -> Found {len(secs)} verified sections in Title {title_num}")
            for i in range(0, len(secs) - 1, 2):
                all_cfr_pairs.append((title_num, domain, secs[i], secs[i + 1]))
            time.sleep(0.3)
        except Exception as exc:
            print(f"  [WARN] Title {title_num} discovery failed: {exc}")

    # Build ~85 CFR clusters (each with 3 documents: Historical 2020 + Current 2025 + Adjacent Role Section)
    for title_num, domain, (part_a, sec_a, label_a), (part_b, sec_b, label_b) in all_cfr_pairs:
        topic = f"{domain}: {label_a or f'Part {part_a} Compliance'}"
        manifest.append({
            "cluster_id": f"REG-{cluster_num:03d}",
            "domain": domain,
            "topic_entity": topic[:180],
            "conflict_axes": ["time", "role"],
            "sources": [
                {
                    "api": "ecfr",
                    "date": "2020-01-01",
                    "title": title_num,
                    "part": part_a,
                    "section": sec_a,
                    "geo_scope": "US-Federal",
                    "effective_start": "2018-01-01",
                    "effective_end": "2022-12-31",
                    "role_scope": f"Primary Entity ({label_a[:50]})"
                },
                {
                    "api": "ecfr",
                    "date": "2025-06-01",
                    "title": title_num,
                    "part": part_a,
                    "section": sec_a,
                    "geo_scope": "US-Federal",
                    "effective_start": "2023-01-01",
                    "effective_end": None,
                    "role_scope": f"Primary Entity ({label_a[:50]})"
                },
                {
                    "api": "ecfr",
                    "date": "2025-06-01",
                    "title": title_num,
                    "part": part_b,
                    "section": sec_b,
                    "geo_scope": "US-Federal",
                    "effective_start": "2023-01-01",
                    "effective_end": None,
                    "role_scope": f"Secondary/Exception Entity ({label_b[:50]})"
                }
            ]
        })
        cluster_num += 1

    # 2. Add 25 Cross-Jurisdiction EU + US Federal Clusters (each with 2-3 documents = ~60 documents)
    for idx, (domain, topic, celex, kw) in enumerate(EURLEX_CATALOG):
        title_num, domain_cfr, (part_a, sec_a, label_a), _ = all_cfr_pairs[idx % len(all_cfr_pairs)]
        manifest.append({
            "cluster_id": f"REG-{cluster_num:03d}",
            "domain": domain,
            "topic_entity": topic,
            "conflict_axes": ["geo", "role"],
            "sources": [
                {
                    "api": "eurlex",
                    "celex_id": celex,
                    "article_keyword": kw,
                    "geo_scope": "EU",
                    "effective_start": "2022-01-01",
                    "effective_end": None,
                    "role_scope": "EU Regulated Entity"
                },
                {
                    "api": "ecfr",
                    "date": "2025-06-01",
                    "title": title_num,
                    "part": part_a,
                    "section": sec_a,
                    "geo_scope": "US-Federal",
                    "effective_start": "2022-01-01",
                    "effective_end": None,
                    "role_scope": f"US Regulated Entity ({label_a[:45]})"
                }
            ]
        })
        cluster_num += 1

    # 3. Add 8 Multi-State Legislative Clusters via OpenStates (each fetches 3 bills x 3 states = ~72 documents)
    for domain, query, states in OPENSTATES_QUERIES:
        sources = []
        for st in states:
            sources.append({
                "api": "openstates",
                "jurisdiction": st,
                "query": query,
                "per_page": 3,
                "geo_scope": STATE_CODES[st],
                "role_scope": f"{st} Regulated Business"
            })
        manifest.append({
            "cluster_id": f"REG-{cluster_num:03d}",
            "domain": domain,
            "topic_entity": f"State-Level Regulation: {query.title()}",
            "conflict_axes": ["geo"],
            "sources": sources
        })
        cluster_num += 1

    return manifest


if __name__ == "__main__":
    m = build_large_manifest()
    with open("manifest.json", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
    print(f"\nGenerated manifest.json with {len(m)} clusters (~350+ target documents)!")
