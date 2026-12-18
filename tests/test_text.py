"""Management report text cutting, on made-up reports."""
import io
import sys
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import ingest_reports  # noqa: E402
import text_extract  # noqa: E402

BODY = ("<p>Innehåll Förvaltningsberättelse 1 Resultaträkning 2 Balansräkning 3</p>"
        "<h1>Förvaltningsberättelse</h1><p>Bolaget säljer cyklar och reservdelar till privatpersoner. "
        + "Under året öppnades en ny butik och försäljningen ökade. " * 8 +
        "</p><h1>Resultaträkning</h1><p>Nettoomsättning 100</p>"
        "<p>Underskrifter: Anna Exempel, styrelseordförande</p>")


def xhtml(body):
    return f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{body}</body></html>'.encode()


def test_the_report_is_cut_between_the_headings_and_skips_the_contents_page():
    piece = text_extract.extract([xhtml(BODY)])
    assert piece.startswith("Bolaget säljer cyklar")
    assert "Resultaträkning" not in piece
    assert "Anna Exempel" not in piece  # the signatures come after the slice


def test_a_report_without_the_headings_gives_nothing():
    assert text_extract.extract([xhtml("<p>Bara siffror</p>")]) is None


def test_entity_declarations_are_refused():
    assert text_extract.extract([b'<!DOCTYPE x [<!ENTITY a "b">]><x/>']) is None


def test_weekly_file_is_ingested_as_text(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("report.xhtml", xhtml(BODY))
    with zipfile.ZipFile(tmp_path / "01_1.zip", "w") as z:
        z.writestr("5560000000_2021-12-31.zip", inner.getvalue())
    out, tmp = tmp_path / "out", tmp_path / "tmp"
    ingest_reports.fetch_and_ingest((tmp_path / "01_1.zip").as_uri(), "2022", out, tmp, text=True)
    row = pq.read_table(out / "2022_01_1.parquet").to_pylist()[0]
    assert row["orgnr"] == "5560000000" and row["text"].startswith("Bolaget säljer cyklar")
    assert list(tmp.iterdir()) == []
