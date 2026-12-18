"""Bolagsverket company file -> Parquet with limited companies only.

The raw file also holds sole traders, whose ID is their personal number. Only
limited companies (AB) are kept, and only IDs, dates and status codes: no names,
addresses or business descriptions.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "raw" / "bolagsverket_bulkfil.zip"
TARGET = ROOT / "data" / "processed" / "company.parquet"

SCHEMA = pa.schema([
    ("orgnr", pa.string()), ("registered_date", pa.date32()),
    ("deregistered_date", pa.date32()), ("deregistration_reason", pa.string()),
    ("bankruptcy_start_date", pa.date32()),
])


def to_date(text: str) -> date | None:
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def bankruptcy_start(procedures: str) -> date | None:
    """Ongoing procedures look like 'KK-AVOMFO$2025-02-13|...'. Concluded cases have none."""
    for part in procedures.split("|"):
        code, _, started = part.partition("$")
        if code == "KK-AVOMFO":
            return to_date(started)
    return None


def company_rows(lines) -> dict[str, dict]:
    """One row per company. Repeated rows are merged, keeping the first non-empty value."""
    reader = csv.DictReader(lines, delimiter=";")
    companies: dict[str, dict] = {}
    for row in reader:
        if row.get("organisationsform") != "AB-ORGFO":
            continue
        orgnr = re.sub(r"\D", "", row["organisationsidentitet"].split("$")[0])[-10:]
        parsed = {
            "orgnr": orgnr,
            "registered_date": to_date(row["registreringsdatum"] or ""),
            "deregistered_date": to_date(row["avregistreringsdatum"] or ""),
            "deregistration_reason": (row["avregistreringsorsak"] or "").split("-")[0] or None,
            "bankruptcy_start_date": bankruptcy_start(row["pagandeAvvecklingsEllerOmstruktureringsforfarande"] or ""),
        }
        if orgnr not in companies:
            companies[orgnr] = parsed
        else:
            companies[orgnr] = {k: companies[orgnr][k] or v for k, v in parsed.items()}
    return companies


def main() -> None:
    with zipfile.ZipFile(SOURCE) as archive, archive.open("bolagsverket_bulkfil.txt") as raw:
        lines = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
        companies = company_rows(lines)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(list(companies.values()), schema=SCHEMA), TARGET)
    print(f"{len(companies):,} limited companies -> {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
