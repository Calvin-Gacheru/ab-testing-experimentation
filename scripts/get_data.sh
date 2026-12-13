#!/usr/bin/env bash
# Download the two public experiment datasets into data/raw/.
#
#   data/raw/cookie_cats.csv  90,189 rows   Kaggle: yufengsui/mobile-games-ab-testing
#   data/raw/hillstrom.csv    64,000 rows   Kevin Hillstrom, MineThatData E-Mail Analytics challenge (2008)
#
# Cookie Cats needs the Kaggle CLI (pip install kaggle + ~/.kaggle/kaggle.json),
# or download it by hand from https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=data/raw
mkdir -p "$RAW"

# ---- Cookie Cats -------------------------------------------------------------
if [ -f "$RAW/cookie_cats.csv" ]; then
  echo "cookie_cats.csv already present."
elif command -v kaggle >/dev/null 2>&1; then
  kaggle datasets download -d yufengsui/mobile-games-ab-testing -p "$RAW" --unzip
else
  echo "Cookie Cats: install the Kaggle CLI or download it manually from"
  echo "  https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing"
  echo "and save it as $RAW/cookie_cats.csv"
fi

# ---- Hillstrom ---------------------------------------------------------------
if [ -f "$RAW/hillstrom.csv" ]; then
  echo "hillstrom.csv already present."
else
  url="http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
  if curl -fsSL "$url" -o "$RAW/hillstrom.csv"; then
    echo "Downloaded hillstrom.csv"
  else
    rm -f "$RAW/hillstrom.csv"
    echo "Hillstrom: download failed. Get it from the MineThatData blog (search"
    echo "'Kevin Hillstrom MineThatData E-Mail Analytics Data Mining Challenge') or the"
    echo "scikit-uplift package (sklift.datasets.fetch_hillstrom), and save it as $RAW/hillstrom.csv"
  fi
fi

python - <<'PY'
import pandas as pd
from pathlib import Path
expected = {"cookie_cats.csv": 90_189, "hillstrom.csv": 64_000}
for name, n in expected.items():
    p = Path("data/raw") / name
    if p.exists():
        rows = len(pd.read_csv(p))
        print(f"{name}: {rows:,} rows", "OK" if rows == n else f"(expected {n:,})")
    else:
        print(f"{name}: MISSING")
PY
