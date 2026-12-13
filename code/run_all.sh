#!/usr/bin/env bash
# Runs every experiment in the paper. Finished stages are skipped, so the script can be restarted.
# Usage:  DATA=/path/to/csv/folder bash run_all.sh        (optionally PY=/path/to/python)
set -u
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
PY="${PY:-python}"
: "${DATA:?set DATA to the folder containing METR-LA.csv and PEMS-BAY.csv}"
GRAPHS="${GRAPHS:-../graphs}"
OUT="${OUT:-../results}"
mkdir -p "$OUT"
LOG="$OUT/run.log"

metr() { "$PY" run.py "$1" --dataset metr-la  --data "$DATA" --graph "$GRAPHS/adj_mx.pkl"     --out "$OUT" "${@:2}" >> "$LOG" 2>&1 || echo "FAILED metr-la $*"  >> "$LOG"; }
bay()  { "$PY" run.py "$1" --dataset pems-bay --data "$DATA" --graph "$GRAPHS/adj_mx_bay.pkl" --out "$OUT" "${@:2}" >> "$LOG" 2>&1 || echo "FAILED pems-bay $*" >> "$LOG"; }

echo "start $(date)" >> "$LOG"
metr select                                                  # lambda, gamma, edges on the validation period
[ -f "$OUT/metr-la_params.json" ] || { echo "selection failed, stopping" >> "$LOG"; exit 1; }
cp "$OUT/metr-la_params.json" "$OUT/pems-bay_params.json"   # no retuning on PEMS-BAY

metr eval --seeds 0 1 2 3 4 5 6 7 8 9
bay  eval --seeds 0 1 2 3 4
metr ensemble --seeds 0 1 2 3 4
metr eval --backbone gwnet --seeds 0 1 2
metr eval --backbone dcrnn --seeds 0 1 2
metr eval --backbone staeformer --batch 16 --seeds 0 1 2
"$PY" aggregate.py "$OUT/results" "$OUT/summary_by_seed.csv" >> "$LOG" 2>&1
echo "ALL DONE $(date)" >> "$LOG"

# Extra experiments of the second revision round (failure rates, abrupt shift, zero-speed rule)
"$PY" extra.py --dataset metr-la  --data "$DATA" --graph "$GRAPHS/adj_mx.pkl"     --out "$OUT" --seeds 0 1 2 3 4 >> "$LOG" 2>&1 || echo "FAILED extra metr-la"  >> "$LOG"
"$PY" extra.py --dataset pems-bay --data "$DATA" --graph "$GRAPHS/adj_mx_bay.pkl" --out "$OUT" --seeds 0 1 2 3 4 >> "$LOG" 2>&1 || echo "FAILED extra pems-bay" >> "$LOG"
"$PY" extra_tables.py "$OUT/extra" "$OUT/extra" "$OUT/summary_by_seed.csv" >> "$LOG" 2>&1
