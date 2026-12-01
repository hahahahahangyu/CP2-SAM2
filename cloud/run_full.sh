#!/usr/bin/env bash
# Full-size run (2026-12-01): all 1,183 Pothole Mix pothole images and 1,183 dark NPD images,
# with grouped CIs. Writes *_all files next to the original 186/280-image results, which stay untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export POTHOLEMIX_ROOT=${POTHOLEMIX_ROOT:-data/raw/pothole-mix}
NPD_ROOT=${NPD_ROOT:-data/raw/NPD}
NPD_SPLITS=(--split test valid train --train-sample 333 --seed 0)

echo "== benchmark (1,183 images x 4 levels x 5 methods)"
python scripts/benchmark.py --manifest data/manifests/potholemix_all.csv --out results/benchmark_all.csv

echo "== NPD night check, centre-point prompt"
python scripts/night_check.py --npd "$NPD_ROOT" "${NPD_SPLITS[@]}" --out results/night_check_all.csv

echo "== NPD night check, box prompt"
python scripts/night_check.py --npd "$NPD_ROOT" "${NPD_SPLITS[@]}" --box-prompt --out results/night_check_box_all.csv

echo "== stats (grouped CIs)"
G=(--groups data/groups/potholemix_groups.csv --night-groups data/groups/npd_groups.csv)
python scripts/analyze.py --bench results/benchmark_all.csv --night results/night_check_all.csv "${G[@]}" --by-source --out results/tables_all
python scripts/analyze.py --bench results/benchmark_all.csv --night results/night_check_box_all.csv "${G[@]}" --out results/tables_all_nightbox
echo "== done"
