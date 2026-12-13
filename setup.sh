#!/usr/bin/env bash
# One-command setup (macOS / Linux / WSL / Git Bash):
#   ./setup.sh        venv, install abkit, get data, run tests, re-run the notebook
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"

echo "==> 1/4  Virtual environment (.venv) and install"
[ -d .venv ] || "$PYTHON" -m venv .venv
# shellcheck disable=SC1091
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; else source .venv/Scripts/activate; fi
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt
python -m pip install --quiet -e .

echo "==> 2/4  Data"
bash scripts/get_data.sh

echo "==> 3/4  Unit tests (statistics checked against scipy, statsmodels, simulations and published values)"
python -m pytest

echo "==> 4/4  Execute the walkthrough notebook (writes reports/)"
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 notebooks/ab_testing_walkthrough.ipynb

cat <<'DONE'

Done.
  Notebook:        jupyter lab notebooks/ab_testing_walkthrough.ipynb
  Decision memo:   reports/decision_memo.md
  Use the toolkit: python -c "import abkit as ab; print(ab.sample_size_proportions(0.10, 0.01))"
DONE
