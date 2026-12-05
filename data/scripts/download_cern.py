"""
Download CMS Run 2 open collision data (.root) from the CERN Open Data Portal API.

Usage:
    python data/scripts/download_cern.py --list
    python data/scripts/download_cern.py --record-id 12361 --output-dir data/raw/cern
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

CERN_API_BASE = "https://opendata.cern.ch/api/records"
DEFAULT_CMS_QUERY = "CMS Run2012B DoubleMuParked"


def search_cern_records(query: str = DEFAULT_CMS_QUERY, size: int = 5) -> list[dict[str, Any]]:
    """Query CERN Open Data REST API for matching dataset records."""
    resp = requests.get(
        CERN_API_BASE,
        params={"q": query, "size": size, "type": "Dataset"},
        timeout=30,
    )
    resp.raise_for_status()
    hits = resp.json().get("hits", {}).get("hits", [])
    records = []
    for h in hits:
        meta = h.get("metadata", {})
        files = meta.get("files", [])
        records.append({
            "id": h.get("id"),
            "title": meta.get("title"),
            "experiment": meta.get("experiment"),
            "n_files": len(files),
            "root_files": [
                {"key": f.get("key"), "uri": f.get("uri"), "size": f.get("size")}
                for f in files
                if str(f.get("key", "")).endswith(".root")
            ],
        })
    return records


def download_record_files(
    record_id: str | int,
    output_dir: str | Path = "data/raw/cern",
    max_files: int = 1,
) -> list[Path]:
    """Download .root files from a specific CERN Open Data record ID."""
    resp = requests.get(f"{CERN_API_BASE}/{record_id}", timeout=30)
    resp.raise_for_status()
    meta = resp.json().get("metadata", {})
    files = [f for f in meta.get("files", []) if str(f.get("key", "")).endswith(".root")]
    if not files:
        raise ValueError(f"No .root files found in CERN record {record_id}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    for f_info in files[:max_files]:
        key = Path(f_info["key"]).name
        uri = f_info["uri"]
        # Convert xrootd URI to HTTPS portal file endpoint when needed
        if uri.startswith("root://eospublic.cern.ch/"):
            http_url = f"https://opendata.cern.ch/record/{record_id}/files/{key}"
        else:
            http_url = uri

        dest = out / key
        if dest.exists():
            downloaded.append(dest)
            continue

        with requests.get(http_url, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(dest, "wb") as fh, tqdm(
                total=total, unit="B", unit_scale=True, desc=key
            ) as pbar:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    fh.write(chunk)
                    pbar.update(len(chunk))
        downloaded.append(dest)

    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="CERN Open Data downloader")
    parser.add_argument("--list", action="store_true", help="List matching CERN Open Data records")
    parser.add_argument("--query", type=str, default=DEFAULT_CMS_QUERY)
    parser.add_argument("--record-id", type=str, default=None)
    parser.add_argument("--max-files", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default="data/raw/cern")
    args = parser.parse_args()

    if args.list or args.record_id is None:
        records = search_cern_records(query=args.query)
        print(json.dumps(records, indent=2))
        return

    paths = download_record_files(
        args.record_id, output_dir=args.output_dir, max_files=args.max_files
    )
    print(f"Downloaded {len(paths)} file(s): {[str(p) for p in paths]}")


if __name__ == "__main__":
    main()
