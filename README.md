# Missingness Stratified Adaptive Conformal Prediction for Traffic Speed Forecasting Under Sensor Failure

Code and per-seed results for the manuscript submitted to *Discover Computing*.

The method (GMSC+ACI-CQR and its residual variant GMSC+ACI) wraps a traffic forecaster in a conformal
calibration that is stratified by a graph-aware missingness statistic and updated online, per stratum,
using only outcomes that have already been observed (feedback delay = forecast horizon).

## Repository layout

| Path | Contents |
|---|---|
| `code/data.py` | Data loading, chronological 60/10/10/20 split, road graph, sensor-failure scenarios |
| `code/models.py` | GCGRU backbone and the DCRNN, Graph WaveNet and STAEformer comparisons |
| `code/forecast.py` | Training (Huber and pinball losses, missingness augmentation) and prediction |
| `code/conformal.py` | Conformal quantile, stratified score banks, per-stratum ACI with delayed feedback, EnbPI and SPCI baselines, result summaries |
| `code/run.py` | Experiment driver: `select` (validation-period tuning), `eval`, `ensemble` |
| `code/run_all.sh` | Runs every experiment in the paper |
| `code/aggregate.py` | Builds `summary_by_seed.csv` from the per-seed result files |
| `code/extra.py` | Failure-rate sweep, abrupt speed shift and zero-speed rule (reuses the trained models) |
| `code/extra_tables.py` | Tables for the extra experiments |
| `code/convert_h5.py` | Converts the DCRNN `.h5` speed files to the CSV files the code reads |
| `results/params/` | Hyperparameters selected on the validation period (`lam`, `gamma`, stratum `edges`) and the full selection grid |
| `results/per_seed/` | Per-seed metadata: point accuracy, ACI update counts, matched-coverage widths, run times |
| `results/extra/` | Per-seed summary of the extra experiments and missingness statistics of every split |
| `results/summary_by_seed.csv` | One row per dataset x backbone x seed x scenario x horizon x level x method: coverage, width, Winkler score, coverage and size of every missingness stratum, worst-stratum coverage, coverage at outage onset, rush-hour and off-peak coverage, and daily coverage sums |

## Data

Both datasets and road graphs come from the DCRNN repository, <https://github.com/liyaguang/DCRNN>:

1. Download `metr-la.h5` and `pems-bay.h5` (linked from the DCRNN README) and convert them:
   ```
   python code/convert_h5.py metr-la.h5  data/METR-LA.csv
   python code/convert_h5.py pems-bay.h5 data/PEMS-BAY.csv
   ```
2. Download `adj_mx.pkl` and `adj_mx_bay.pkl` from `data/sensor_graph` into `graphs/`.
   The graph files are Python pickles; `data.py` opens them with a restricted unpickler that only
   allows the types these files contain.

A speed of exactly 0 is treated as a missing reading.

## Reproducing the results

```
pip install -r requirements.txt
cd code
DATA=../data bash run_all.sh
```

The script tunes the hyperparameters on the METR-LA validation period, reuses them unchanged on
PEMS-BAY, trains all models, evaluates every method under the seven failure scenarios, and writes
`results/summary_by_seed.csv`. Every stage is resumable.

## Failure scenarios

`clean`, `mcar20`, `mcar40`, `window_block` (used to build the calibration banks) and `burst`,
`random_outage`, `cluster_outage` (held out from calibration and tuning). See `data.py` and Section 3
of the paper.

## Licence

No licence has been chosen yet; please contact the authors before reusing the code.
