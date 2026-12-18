"""Read the figures out of one Swedish iXBRL annual report.

Two things differ between accounting programs, so neither is relied on:
  * context ids ("balans0", "BALANS0"): contexts are matched by their DATES instead;
  * number layout: the iXBRL `scale` and `sign` attributes are applied to the text.

The same figure often appears twice: exact in the statements and rounded to thousands in
the multi-year overview. The most precise one (smallest scale) wins.

Only figures and filing dates are read. Signatory names are never extracted.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import date, timedelta

XBRLI = "{http://www.xbrl.org/2003/instance}"

# output column -> taxonomy element names, first match wins
CONCEPTS = {
    "net_turnover": ("Nettoomsattning",),
    "operating_result": ("Rorelseresultat",),
    "result_after_financial": ("ResultatEfterFinansiellaPoster",),
    "net_profit": ("AretsResultat",),
    "personnel_costs": ("Personalkostnader",),
    "employees": ("MedelantaletAnstallda",),
    "total_assets": ("Tillgangar",),
    "equity": ("EgetKapital",),
    "share_capital": ("Aktiekapital",),
    "cash": ("KassaBank", "KassaBankExklRedovisningsmedel"),
    "untaxed_reserves": ("ObeskattadeReserver",),
    "current_liabilities": ("KortfristigaSkulder",),
    "equity_ratio_reported": ("Soliditet",),
}
MONETARY = [c for c in CONCEPTS if c not in ("employees", "equity_ratio_reported")]


def parse_number(text: str, fmt: str | None, scale: str | None, sign: str | None) -> float | None:
    """Turn the displayed text of an ix:nonFraction into a number. None if unreadable."""
    cleaned = re.sub(r"\s", "", text)  # also removes non-breaking and thin spaces
    style = (fmt or "").split(":")[-1].lower()
    if style in ("numspacecomma", "numcomma", "numdotcomma", "num-comma-decimal"):
        cleaned = cleaned.replace(".", "").replace(",", ".")
    elif style in ("numcommadot", "num-dot-decimal", "numdotdecimal"):
        cleaned = cleaned.replace(",", "")
    elif style in ("fixed-zero", "zerodash", "numdash"):
        return 0.0
    elif style:
        return None
    if not re.fullmatch(r"-?\d+(\.\d+)?", cleaned):
        return None
    value = float(cleaned) * 10 ** int(scale or 0)
    return -value if sign == "-" else value


def _date(text: str | None) -> date | None:
    try:
        return date.fromisoformat((text or "").strip()[:10])
    except ValueError:
        return None


def _contexts(root: ET.Element) -> dict[str, tuple[date | None, date | None]]:
    """context id -> (start, end). Instants have start None. Dimensioned contexts are skipped."""
    out = {}
    for ctx in root.iter(f"{XBRLI}context"):
        if ctx.find(f"{XBRLI}scenario") is not None or ctx.find(f"{XBRLI}entity/{XBRLI}segment") is not None:
            continue
        instant = ctx.findtext(f"{XBRLI}period/{XBRLI}instant")
        if instant:
            out[ctx.get("id")] = (None, _date(instant))
        else:
            out[ctx.get("id")] = (
                _date(ctx.findtext(f"{XBRLI}period/{XBRLI}startDate")),
                _date(ctx.findtext(f"{XBRLI}period/{XBRLI}endDate")),
            )
    return out


def parse_report(raw: bytes, fiscal_end_hint: date | None = None) -> dict:
    """Parse one xhtml document. Raises ValueError for documents we refuse or cannot read."""
    if b"<!ENTITY" in raw:
        raise ValueError("entity declarations are not accepted")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError(f"not well-formed XML: {exc}") from exc

    numbers: list[tuple[str, str, float | None, str, int]] = []  # concept, context, value, unit, scale
    texts: dict[str, str] = {}
    for el in root.iter():
        kind = el.tag.rsplit("}", 1)[-1]
        if kind not in ("nonFraction", "nonNumeric"):
            continue
        name = el.get("name", "").split(":")[-1]
        content = "".join(el.itertext()).strip()
        if kind == "nonFraction":
            value = parse_number(content, el.get("format"), el.get("scale"), el.get("sign"))
            numbers.append((name, el.get("contextRef", ""), value, el.get("unitRef", ""), int(el.get("scale") or 0)))
        elif name in ("RakenskapsarForstaDag", "RakenskapsarSistaDag",
                      "UnderskriftFastallelseintygDatum", "UndertecknandeDatum", "Redovisningsvaluta"):
            texts.setdefault(name, content)

    contexts = _contexts(root)
    units = {u.get("id"): (u.findtext(f"{XBRLI}measure") or "").split(":")[-1] for u in root.iter(f"{XBRLI}unit")}
    fiscal_end = _date(texts.get("RakenskapsarSistaDag")) or fiscal_end_hint
    fiscal_start = _date(texts.get("RakenskapsarForstaDag"))
    if fiscal_start is None:
        starts = [s for s, e in contexts.values() if s and e == fiscal_end]
        fiscal_start = starts[0] if starts else None
    previous_end = fiscal_start - timedelta(days=1) if fiscal_start else None

    row: dict = {
        "fiscal_start": fiscal_start,
        "fiscal_end": fiscal_end,
        "certificate_date": _date(texts.get("UnderskriftFastallelseintygDatum")),
        "signing_date": _date(texts.get("UndertecknandeDatum")),
        "currency": None,
        "conflicts": 0,
        "unreadable_numbers": sum(n[2] is None for n in numbers),
    }
    for column, names in CONCEPTS.items():
        for suffix, period_end in (("", fiscal_end), ("_prev", previous_end)):
            found: list[tuple[int, float, str]] = []  # scale, value, unit
            for wanted in names:
                for name, ctx, value, unit_ref, scale in numbers:
                    if name == wanted and value is not None and period_end \
                            and contexts.get(ctx, (None, None))[1] == period_end:
                        found.append((scale, value, unit_ref))
                if found:
                    break
            if not found:
                row[column + suffix] = None
                continue
            scale, best, unit_ref = min(found, key=lambda f: f[0])
            row[column + suffix] = best
            if any(abs(value - best) > 10 ** max(s, scale) for s, value, _ in found):
                row["conflicts"] += 1
            if column == "total_assets" and suffix == "":
                row["currency"] = units.get(unit_ref) or unit_ref
    return row


def parse_documents(documents: list[bytes], fiscal_end_hint: date | None = None) -> dict:
    """Some filings hold two documents (report and audit report). Keep the one with the figures."""
    rows, error = [], None
    for raw in documents:
        try:
            rows.append(parse_report(raw, fiscal_end_hint))
        except ValueError as exc:
            error = exc
    if not rows:
        raise error or ValueError("no document")
    return max(rows, key=lambda r: sum(r[c] is not None for c in CONCEPTS))
