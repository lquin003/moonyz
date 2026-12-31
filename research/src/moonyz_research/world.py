"""Downloads dated measures of the market and the world to the private folder.

Prices come from Yahoo. The two indexes count newspaper articles, so they measure how much the
papers wrote about a subject that day:
- policy uncertainty: Baker, Bloom and Davis, policyuncertainty.com
- geopolitical risk (wars, threats, terror): Caldara and Iacoviello, matteoiacoviello.com

Both are revised a little after they first appear, and only the latest version can be downloaded.
"""
import csv
import json
import os
from datetime import date, datetime
from io import StringIO
from pathlib import Path

import xlrd

from moonyz.market import NY
from moonyz.prices import CHART
from moonyz.sources.base import fetch

from .archive import parse_daily
from .history import research_folder

POLICY = "https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv"
RISK = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
SYMBOLS = {"fear index": "%5EVIX", "interest rate": "%5ETNX", "oil": "CL%3DF",
           "dollar": "DX-Y.NYB"}
FIRST = "2015-12-01"  # a year before the first filing, for comparing with what was normal
AGENT = "Mozilla/5.0"
Series = list[tuple[date, float]]  # oldest first


def parse_policy(data: bytes) -> list[list]:
    """[day, value] from the policy uncertainty file. Its last lines can be notes."""
    rows = [row for row in csv.DictReader(StringIO(data.decode("utf-8", "replace")))
            if (row["day"] or "").strip().isdigit() and row["daily_policy_index"]]
    return [[date(int(row["year"]), int(row["month"]), int(row["day"])).isoformat(),
             float(row["daily_policy_index"])] for row in rows]


def parse_risk(data: bytes) -> list[list]:
    """[day, value] from the geopolitical risk spreadsheet."""
    sheet = xlrd.open_workbook(file_contents=data).sheet_by_index(0)
    names = sheet.row_values(0)
    days, values = (sheet.col_values(names.index(name), 1) for name in ("DAY", "GPRD"))
    return [[datetime.strptime(str(day)[:8], "%Y%m%d").date().isoformat(), value]
            for day, value in zip(days, values, strict=True) if day and value != ""]


def download_world(folder: Path, now: datetime) -> dict[str, int]:
    """Save every series, or nothing if one is missing. Returns the number of days of each."""
    # Daily prices, of which only the close is needed.
    today = now.astimezone(NY).date().isoformat()
    found = {}
    for name, symbol in SYMBOLS.items():
        page = fetch(CHART + symbol, agent=AGENT, params={"range": "10y", "interval": "1d"})
        found[name] = [[day, closed] for day, _, closed, _ in parse_daily(page, today)]

    # The two newspaper indexes.
    found["policy uncertainty"] = parse_policy(fetch(POLICY, agent=AGENT))
    found["geopolitical risk"] = parse_risk(fetch(RISK, agent=AGENT))
    found = {name: sorted(row for row in rows if row[0] >= FIRST) for name, rows in found.items()}

    # Written to a new file first, so a crash cannot damage the old one.
    path = _path(folder)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(found))
    os.chmod(temporary, 0o600)
    temporary.replace(path)
    return {name: len(rows) for name, rows in found.items()}


def _path(folder: Path) -> Path:
    return research_folder(folder) / "world.json"


def saved_world(folder: Path) -> dict[str, Series]:
    """Every saved series, or nothing if they have not been downloaded."""
    path = _path(folder)
    saved = json.loads(path.read_text()) if path.exists() else {}
    return {name: [(date.fromisoformat(day), value) for day, value in rows]
            for name, rows in saved.items()}
