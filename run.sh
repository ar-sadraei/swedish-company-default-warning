#!/bin/sh
# Rebuild everything from the files in data/raw. Run from anywhere.
set -eu
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY -m pytest -q
$PY src/ingest_company.py
$PY src/ingest_reports.py data/raw/annual-*/*.zip
.venv/bin/dbt build --project-dir dbt --profiles-dir dbt --no-send-anonymous-usage-stats --quiet
$PY src/train.py
$PY src/explain.py
$PY src/log_stage1.py
$PY src/calibrate.py   # needs reports filed in 2021, 2022 and 2023
$PY src/competing.py
$PY src/conformal.py
[ -d data/processed/text ] && $PY src/text_experiment.py   # only when the text was downloaded
