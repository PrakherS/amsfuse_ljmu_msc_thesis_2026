#!/usr/bin/env python3
"""
AMSFuse literature search - export arXiv search results to RIS (for Mendeley)
and CSV (for screening), using the official arXiv API.

It runs the three arXiv searches from the search log (A-ARX, B1-ARX, B2-ARX),
in the abstract or title fields and with the same filters, and writes for each:
    <ID>.ris            import into the matching Mendeley collection
    <ID>_screening.csv  one row per paper, with an empty 'Decision' column
plus summary.csv, the number of results per search, for the Notes column.

Uses only the Python standard library. Requires internet access to export.arxiv.org.

Usage:
    python arxiv_export.py                 # all three searches
    python arxiv_export.py --only A-ARX    # one search
"""
import argparse
import csv
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

API = "http://export.arxiv.org/api/query"
PAGE = 200          # results per request
PAUSE = 3.0         # seconds between requests, as the arXiv API terms ask
NS = {"a": "http://www.w3.org/2005/Atom",
      "arxiv": "http://arxiv.org/schemas/atom",
      "os": "http://a9.com/-/spec/opensearch/1.1/"}


# Join the terms with OR for one field, for example (abs:x OR abs:"y z").
def any_of(field, terms):
    return "(" + " OR ".join(f"{field}:{t}" for t in terms) + ")"


DATES_2017_2026 = "submittedDate:[201701010000 TO 202612312359]"

SEARCHES = {
    # A-ARX: three abstract rows joined by AND; Computer Science; 2017-2026
    "A-ARX": {
        "query": " AND ".join([
            any_of("abs", ["microservice", "microservices", '"cloud service"', '"online service"']),
            any_of("abs", ['"anomaly detection"', '"failure detection"', '"root cause analysis"']),
            any_of("abs", ["logs", "metrics", "traces", "multimodal"]),
            DATES_2017_2026]),
        "cs_only": True},
    # B1-ARX: two abstract rows joined by AND; 2017-2026
    "B1-ARX": {
        "query": " AND ".join([
            any_of("abs", ['"cross-modal attention"', '"multimodal fusion"', '"late fusion"', '"gated fusion"']),
            any_of("abs", ['"anomaly detection"', '"failure diagnosis"', '"root cause analysis"']),
            DATES_2017_2026]),
        "cs_only": False},
    # B2-ARX: title terms joined by OR; no year limit
    "B2-ARX": {
        "query": any_of("ti", ['"missing modality"', '"missing modalities"',
                               '"incomplete modalities"', '"modality dropout"']),
        "cs_only": False},
}


# Ask the arXiv API for one page of results and return the raw XML.
def fetch(query, start, n):
    params = urllib.parse.urlencode({"search_query": query, "start": start, "max_results": n,
                                     "sortBy": "submittedDate", "sortOrder": "ascending"})
    req = urllib.request.Request(f"{API}?{params}", headers={"User-Agent": "AMSFuse-thesis-search/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


# Read the XML page and return the total hit count and the list of papers.
def parse(xml_bytes):
    root = ET.fromstring(xml_bytes)
    total = int(root.findtext("os:totalResults", default="0", namespaces=NS))
    papers = []
    for e in root.findall("a:entry", NS):
        abs_url = e.findtext("a:id", default="", namespaces=NS).strip()
        arxiv_id = abs_url.rsplit("/abs/", 1)[-1]
        prim = e.find("arxiv:primary_category", NS)
        papers.append({
            "arxiv_id": arxiv_id,
            "title": " ".join(e.findtext("a:title", default="", namespaces=NS).split()),
            "authors": [" ".join(a.findtext("a:name", default="", namespaces=NS).split())
                        for a in e.findall("a:author", NS)],
            "year": e.findtext("a:published", default="", namespaces=NS)[:4],
            "abstract": " ".join(e.findtext("a:summary", default="", namespaces=NS).split()),
            "doi": (e.findtext("arxiv:doi", default="", namespaces=NS) or "").strip(),
            "journal_ref": " ".join((e.findtext("arxiv:journal_ref", default="", namespaces=NS) or "").split()),
            "primary_category": prim.get("term", "") if prim is not None else "",
            "url": abs_url,
        })
    return total, papers


# Run one search page by page, remove repeats, save the RIS and CSV files and return a summary row.
def run_search(sid, spec, out):
    print(f"\n{sid}\n  query: {spec['query']}")
    first = fetch(spec["query"], 0, PAGE)
    total, papers = parse(first)
    print(f"  arXiv reports {total} results")
    start = len(papers)
    while start < total:
        time.sleep(PAUSE)
        _, more = parse(fetch(spec["query"], start, PAGE))
        if not more:            # the API occasionally returns an empty page; retry once
            time.sleep(PAUSE * 2)
            _, more = parse(fetch(spec["query"], start, PAGE))
            if not more:
                print(f"  stopped early at {start}: empty page returned twice")
                break
        papers += more
        start += len(more)
        print(f"  fetched {start}/{total}")
    seen, unique = set(), []
    for p in papers:            # guard against repeats across pages
        if p["arxiv_id"] not in seen:
            seen.add(p["arxiv_id"]); unique.append(p)
    kept = [p for p in unique if p["primary_category"].startswith("cs.")] if spec["cs_only"] else unique
    write_ris(out / f"{sid}.ris", kept)
    write_csv(out / f"{sid}_screening.csv", kept)
    print(f"  wrote {len(kept)} records" + (" (Computer Science primary category only)" if spec["cs_only"] else ""))
    return {"search_id": sid, "api_total": total, "fetched": len(unique), "exported": len(kept),
            "cs_filter": spec["cs_only"], "query": spec["query"],
            "run_date": time.strftime("%d/%m/%Y")}


# Write the papers to an RIS file that Mendeley can import.
def write_ris(path, papers):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for p in papers:
            f.write("TY  - JOUR\n")
            f.write(f"TI  - {p['title']}\n")
            for a in p["authors"]:
                f.write(f"AU  - {a}\n")
            f.write(f"PY  - {p['year']}\n")
            f.write("JO  - arXiv preprint\n")
            f.write(f"AB  - {p['abstract']}\n")
            if p["doi"]:
                f.write(f"DO  - {p['doi']}\n")
            f.write(f"UR  - {p['url']}\n")
            note = f"arXiv:{p['arxiv_id']}; primary category {p['primary_category']}"
            if p["journal_ref"]:
                note += f"; published as: {p['journal_ref']}"
            f.write(f"N1  - {note}\n")
            f.write("ER  - \n\n")


# Write the papers to a CSV file with empty Decision and Reason columns for screening.
def write_csv(path, papers):
    cols = ["Decision", "Reason", "arxiv_id", "title", "authors", "year", "primary_category",
            "doi", "journal_ref", "url", "abstract"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for p in papers:
            w.writerow({**p, "authors": "; ".join(p["authors"]), "Decision": "", "Reason": ""})


# Read the options, run each search and write summary.csv.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=list(SEARCHES), help="run a single search")
    ap.add_argument("--out-dir", default="arxiv_export_out")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sid, spec in SEARCHES.items():
        if a.only and sid != a.only:
            continue
        rows.append(run_search(sid, spec, out))
        time.sleep(PAUSE)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\nDone. Files are in {out}/")


if __name__ == "__main__":
    main()
