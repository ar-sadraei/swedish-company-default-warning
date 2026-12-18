"""Weekly annual report zips -> one Parquet file per zip.

Local files (default):   python src/ingest_reports.py data/raw/annual-2022/*.zip
Stream a filing year:    python src/ingest_reports.py --fetch-year 2022 --max-files 4
  Downloads one weekly file (about 90 MB), parses it, deletes it, then takes the next.
  A whole year is about 15 GB of traffic (2022), so ask yourself before running it.
Already-written Parquet files are skipped, so an interrupted run can be restarted.
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import ssl
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import date
from pathlib import Path

import certifi
import pyarrow as pa
import pyarrow.parquet as pq

from ixbrl import CONCEPTS, parse_documents

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "processed" / "reports"
TMP_DIR = ROOT / "data" / "raw" / "tmp"
LISTING = "https://vardefulla-datamangder.bolagsverket.se/arsredovisningar-bulkfiler"
ENTRY_NAME = re.compile(r"^(\d{10})_(\d{4}-\d\d-\d\d)\.zip$")
MAX_DOCUMENT_BYTES = 50_000_000  # refuse oversized entries instead of loading them
# Some Python installs ship without root certificates; certifi's bundle keeps verification on.
TLS = ssl.create_default_context(cafile=certifi.where())

SCHEMA = pa.schema(
    [("orgnr", pa.string()), ("source_file", pa.string()),
     ("fiscal_start", pa.date32()), ("fiscal_end", pa.date32()),
     ("certificate_date", pa.date32()), ("signing_date", pa.date32()),
     ("currency", pa.string()), ("conflicts", pa.int32()), ("unreadable_numbers", pa.int32())]
    + [(c + s, pa.float64()) for c in CONCEPTS for s in ("", "_prev")]
)


def read_weekly_zip(path: Path) -> tuple[list[dict], int]:
    """Return (rows, number of entries that could not be read)."""
    rows, failed = [], 0
    with zipfile.ZipFile(path) as outer:
        for entry in outer.namelist():
            match = ENTRY_NAME.match(entry)
            if not match:
                failed += 1
                continue
            try:
                with zipfile.ZipFile(io.BytesIO(outer.read(entry))) as inner:
                    docs = [i for i in inner.infolist() if i.filename.endswith((".xhtml", ".html"))]
                    if not 1 <= len(docs) <= 3 or any(d.file_size > MAX_DOCUMENT_BYTES for d in docs):
                        raise ValueError("expected one to three documents of normal size")
                    row = parse_documents([inner.read(d) for d in docs], date.fromisoformat(match.group(2)))
            except (ValueError, zipfile.BadZipFile):
                failed += 1
                continue
            row.update(orgnr=match.group(1), source_file=path.name)
            rows.append(row)
    return rows, failed


def ingest_file(path: Path, out_dir: Path = OUT_DIR, year: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{year or path.parent.name.split('-')[-1]}_{path.stem}.parquet"
    if target.exists():
        print(f"{path.name}: already ingested, skipped")
        return
    rows, failed = read_weekly_zip(path)
    partial = target.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), partial)
    partial.replace(target)  # a half-written file never looks finished
    print(f"{path.name}: {len(rows)} reports, {failed} unreadable")


def list_year(year: int) -> list[str]:
    keys, marker = [], ""
    while True:
        url = f"{LISTING}?prefix=arsredovisningar/&delimiter=\\"
        if marker:
            url += "&marker=" + urllib.parse.quote(marker)
        with urllib.request.urlopen(url, timeout=60, context=TLS) as response:
            root = ET.fromstring(response.read())
        namespace = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
        keys += [c.findtext(namespace + "Key") for c in root.findall(namespace + "Contents")]
        marker = root.findtext(namespace + "NextMarker")
        if not marker:
            break
    wanted = re.compile(rf"^arsredovisningar/{year}/[\w.-]+\.zip$")
    return sorted(k for k in keys if wanted.match(k))


def fetch_and_ingest(url: str, year: str, out_dir: Path = OUT_DIR, tmp_dir: Path = TMP_DIR) -> None:
    """Download one weekly file, ingest it and always delete the download."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    name = url.rsplit("/", 1)[-1]
    if (out_dir / f"{year}_{Path(name).stem}.parquet").exists():
        print(f"{name}: already ingested, skipped")
        return
    local = tmp_dir / name
    try:
        with urllib.request.urlopen(url, timeout=300, context=TLS) as response, local.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        ingest_file(local, out_dir, year)
    finally:
        local.unlink(missing_ok=True)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--fetch-year", type=int)
    parser.add_argument("--max-files", type=int, help="with --fetch-year: take this many, spread across the year")
    args = parser.parse_args(argv)

    if args.fetch_year:
        keys = list_year(args.fetch_year)
        if args.max_files and args.max_files < len(keys):
            step = len(keys) / args.max_files
            keys = [keys[int((i + 0.5) * step)] for i in range(args.max_files)]
        failed = []
        for number, key in enumerate(keys, 1):
            print(f"[{number}/{len(keys)}] ", end="")
            for attempt in range(1, 4):
                try:
                    fetch_and_ingest(f"{LISTING}/{key}", str(args.fetch_year))
                    break
                except (OSError, zipfile.BadZipFile) as exc:  # dropped or cut-off download
                    print(f"{key}: attempt {attempt} failed ({exc})")
                    time.sleep(10 * attempt)
            else:
                failed.append(key)
        if failed:
            sys.exit(f"{len(failed)} files failed, run the same command again: {failed}")
    elif args.files:
        for path in args.files:
            ingest_file(path)
    else:
        parser.error("give zip files or --fetch-year")


if __name__ == "__main__":
    main(sys.argv[1:])
