"""Tests on made-up reports only: no real company data is committed."""
import csv
import io
import sys
import zipfile
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import ingest_company  # noqa: E402
import ingest_reports  # noqa: E402
from ixbrl import parse_documents, parse_number, parse_report  # noqa: E402

FY_END = date(2021, 12, 31)


def context(name, end, start=None):
    period = (f"<xbrli:startDate>{start}</xbrli:startDate><xbrli:endDate>{end}</xbrli:endDate>"
              if start else f"<xbrli:instant>{end}</xbrli:instant>")
    return (f'<xbrli:context id="{name}"><xbrli:entity><xbrli:identifier scheme="x">0</xbrli:identifier>'
            f"</xbrli:entity><xbrli:period>{period}</xbrli:period></xbrli:context>")


def number(name, ctx, text, scale="0", sign=""):
    sign = f' sign="{sign}"' if sign else ""
    return (f'<ix:nonFraction name="se-gen-base:{name}" contextRef="{ctx}" unitRef="money" scale="{scale}"'
            f' format="ixt:numspacecomma"{sign}>{text}</ix:nonFraction>')


def report(*facts):
    contexts = (context("P", "2021-12-31", "2021-01-01") + context("B0", "2021-12-31")
                + context("B1", "2020-12-31"))
    return ('<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"'
            ' xmlns:xbrli="http://www.xbrl.org/2003/instance"><body>' + contexts
            + '<xbrli:unit id="money"><xbrli:measure>iso4217:SEK</xbrli:measure></xbrli:unit>'
            + '<ix:nonNumeric name="se-comp-base:UnderskriftFastallelseintygDatum" contextRef="B0">2022-03-01</ix:nonNumeric>'
            + "".join(facts) + "</body></html>").encode()


@pytest.mark.parametrize("text,scale,sign,expected", [
    ("977 860", "0", None, 977860.0),
    ("978", "3", None, 978000.0),
    ("81,2", "-2", None, 0.812),
    ("1 234", "0", "-", -1234.0),
])
def test_numbers(text, scale, sign, expected):
    assert parse_number(text, "ixt:numspacecomma", scale, sign) == pytest.approx(expected)


def test_unreadable_number_is_none():
    assert parse_number("n/a", "ixt:numspacecomma", "0", None) is None


def test_periods_are_found_by_date_not_by_context_name():
    row = parse_report(report(number("Tillgangar", "B0", "1 000"), number("Tillgangar", "B1", "800")), FY_END)
    assert (row["total_assets"], row["total_assets_prev"], row["currency"]) == (1000.0, 800.0, "SEK")
    assert row["certificate_date"] == date(2022, 3, 1)


def test_exact_figure_beats_rounded_overview():
    row = parse_report(report(number("Tillgangar", "B0", "978", scale="3"), number("Tillgangar", "B0", "977 860")), FY_END)
    assert row["total_assets"] == 977860.0 and row["conflicts"] == 0


def test_real_disagreement_is_counted():
    row = parse_report(report(number("Tillgangar", "B0", "1 000"), number("Tillgangar", "B0", "5 000")), FY_END)
    assert row["conflicts"] == 1


def test_document_with_figures_is_chosen_over_audit_report():
    row = parse_documents([report(), report(number("EgetKapital", "B0", "50"))], FY_END)
    assert row["equity"] == 50.0


def test_entity_declarations_are_refused():
    with pytest.raises(ValueError):
        parse_report(b'<!DOCTYPE x [<!ENTITY a "b">]><x/>')


def weekly_zip(path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("report.xhtml", report(number("Tillgangar", "B0", "10")))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("5560000000_2021-12-31.zip", inner.getvalue())


def test_fetch_ingests_then_deletes_the_download(tmp_path):
    weekly_zip(tmp_path / "01_1.zip")
    out, tmp = tmp_path / "out", tmp_path / "tmp"
    ingest_reports.fetch_and_ingest((tmp_path / "01_1.zip").as_uri(), "2022", out, tmp)
    assert pq.read_table(out / "2022_01_1.parquet").to_pylist()[0]["total_assets"] == 10.0
    assert list(tmp.iterdir()) == []


def test_company_file_keeps_limited_companies_only():
    header = ["organisationsidentitet", "organisationsform", "avregistreringsdatum", "avregistreringsorsak",
              "pagandeAvvecklingsEllerOmstruktureringsforfarande", "registreringsdatum"]
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";")
    writer.writerow(header)
    writer.writerow(["5560000000$ORGNR-IDORG", "AB-ORGFO", "", "", "KK-AVOMFO$2025-02-13", "2001-01-01"])
    writer.writerow(["8001010000$PERSON-IDORG", "E-ORGFO", "", "", "", "2001-01-01"])
    buffer.seek(0)
    companies = ingest_company.company_rows(buffer)
    assert list(companies) == ["5560000000"]
    assert companies["5560000000"]["bankruptcy_start_date"] == date(2025, 2, 13)


def test_later_year_becomes_the_test_set():
    import numpy as np

    import train

    years = np.repeat([2021, 2022], 100)
    y = np.tile([1, 0], 100)
    description, folds = train.split(y, years, np.arange(200))
    (train_index, test_index), = folds
    assert "tested on reports filed in 2022" in description
    assert set(years[train_index]) == {2021} and set(years[test_index]) == {2022}
