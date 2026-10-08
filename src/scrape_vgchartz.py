#!/usr/bin/env python3
"""
vgchartz_scraper.py - collect RAW game sales data from VGChartz's game database. ("https://www.vgchartz.com/games/games.php")

Values are saved exactly as the site shows them (e.g. "0.45m", "N/A",
"21st Oct 18"), so all the cleaning is left for you.

Usage:
    python src/scrape_vgchartz.py --test             # 1 genre, 1 page: check it works
    python src/scrape_vgchartz.py                    # full run (slow on purpose)
    python src/scrape_vgchartz.py --genres Shooter Racing --max-pages 3


Pages are cached in data/raw/html_cache, so re-runs don't hit the site again.
Delete that folder if you want fresh data.
"""
import argparse
import hashlib
import random
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.vgchartz.com/games/games.php"
USER_AGENT = "Mozilla/5.0 (student data science project; contact: faridko@gmail.com)"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "src" else HERE
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = RAW_DIR / "html_cache"                    # git-ignored

# Genre isn't shown as a table column, so we loop over the genre filter instead.
GENRES = [
    "Action", "Action-Adventure", "Adventure", "Board Game", "Education",
    "Fighting", "Misc", "MMO", "Music", "Party", "Platform", "Puzzle",
    "Racing", "Role-Playing", "Sandbox", "Shooter", "Simulation", "Sports",
    "Strategy", "Visual Novel",
]

# Ask the site to show every column it offers.
SHOW_FLAGS = [
    "showtotalsales", "shownasales", "showpalsales", "showjapansales",
    "showothersales", "showpublisher", "showdeveloper", "showreleasedate",
    "showlastupdate", "showvgchartzscore", "showcriticscore",
    "showuserscore", "showshipped",
]


def fetch(params, session, delay):
    """Return page HTML, from cache if available, with retries and backoff."""
    key = hashlib.md5(repr(sorted(params.items())).encode()).hexdigest()
    path = CACHE_DIR / f"{key}.html"
    if path.exists():
        return path.read_text(encoding="utf-8")

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "close",  # fresh connection each time; avoids half-closed sockets
    }
    for attempt in range(4):
        try:
            resp = session.get(BASE_URL, params=params, headers=headers, timeout=60)
        except (requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout) as e:
            wait = 20 * (attempt + 1)
            print(f"  Connection dropped ({type(e).__name__}), waiting {wait}s...")
            time.sleep(wait)
            continue
        if resp.status_code == 200:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(resp.text, encoding="utf-8")
            time.sleep(delay + random.uniform(0, delay))  
            return resp.text
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = 30 * (attempt + 1)
            print(f"  HTTP {resp.status_code}, waiting {wait}s before retrying...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
    raise RuntimeError(f"Gave up after retries: {params}")


def cell_value(cell):
    """Cell text, or the image alt/title (the console column is an icon)."""
    text = cell.get_text(" ", strip=True)
    if text:
        return text
    img = cell.find("img")
    if img:
        return img.get("alt") or img.get("title") or ""
    return ""


def parse_page(html):
    """Parse the results table into a list of dicts keyed by the site's headers."""
    soup = BeautifulSoup(html, "html.parser")
    container = soup.find("div", id="generalBody") or soup
    header, rows = None, []

    for tr in container.find_all("tr"):
        if tr.find("tr"):          # skip layout rows that wrap a nested table
            continue
        cells = tr.find_all(["th", "td"], recursive=False)
        texts = [c.get_text(" ", strip=True).lower() for c in cells]

        # Header row: expand colspans so labels line up with data cells.
        if header is None and "game" in texts and "console" in texts:
            header = []
            for c in cells:
                header += [c.get_text(" ", strip=True)] * int(c.get("colspan", 1))
            continue

        # Data rows contain a text link to a /game/ page.
        links = [a for a in tr.find_all("a", href=True)
                 if "/game/" in a["href"] and a.get_text(strip=True)]
        if header is None or not links:
            continue

        values = [cell_value(c) for c in cells]
        if len(values) == len(header):
            row = dict(zip(header, values))
        else:  # keep the data anyway, flag it for cleaning
            row = {f"col_{i}": v for i, v in enumerate(values)}
            row["layout_mismatch"] = True
        row["game_title"] = links[0].get_text(" ", strip=True)
        row["game_url"] = links[0]["href"]
        rows.append(row)

    return rows


def scrape(genres, max_pages, results, delay):
    session = requests.Session()
    all_rows = []
    for genre in genres:
        for page in range(1, max_pages + 1):
            params = {
                "page": page, "results": results, "order": "Sales",
                "ownership": "Both", "direction": "DESC", "genre": genre,
                **{flag: 1 for flag in SHOW_FLAGS},
            }
            html = fetch(params, session, delay)
            rows = parse_page(html)
            print(f"{genre:<17} page {page:>3}: {len(rows)} rows")

            if not rows:
                if page == 1 and not all_rows:
                    (RAW_DIR / "debug_page.html").write_text(html, encoding="utf-8")
                    print("  No rows on the very first page. The site layout may have "
                          "changed or the request was blocked. Saved data/raw/debug_page.html "
                          "so you can inspect it.")
                break

            for r in rows:
                r["genre"] = genre
                r["scraped_page"] = page
            all_rows.extend(rows)

            if len(rows) < results:  # last page for this genre
                break
    return pd.DataFrame(all_rows)


def main():
    ap = argparse.ArgumentParser(description="Scrape raw VGChartz game data.")
    ap.add_argument("--genres", nargs="+", default=GENRES)
    ap.add_argument("--max-pages", type=int, default=200)
    ap.add_argument("--results", type=int, default=50, help="rows per page")
    ap.add_argument("--delay", type=float, default=3.0, help="base seconds between requests")
    ap.add_argument("--out", default=str(RAW_DIR / "vgchartz_raw.csv"))
    ap.add_argument("--test", action="store_true", help="1 genre, 1 page")
    args = ap.parse_args()

    if args.test:
        args.genres, args.max_pages, args.out = ["Shooter"], 1, str(RAW_DIR / "vgchartz_test.csv")

    df = scrape(args.genres, args.max_pages, args.results, args.delay)
    df.to_csv(args.out, index=False)
    print(f"\nSaved {len(df):,} rows x {df.shape[1]} columns to {args.out}")
    if not df.empty:
        print(df.head().to_string())


if __name__ == "__main__":
    main()
