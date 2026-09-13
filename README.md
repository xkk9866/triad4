# TRIAD

Three-view latent-state inference for wearable stress sensing.

**Code:** https://github.com/xkk9866/triad4

TRIAD estimates a latent activation state from three views a wearable study already collects: the designed condition, one primary questionnaire, and physiology. The fit returns a posterior, a deployed detector, a manipulation check per condition, a report-noise rate, and an AUC ceiling.

This repository contains the estimator, processed window features, experiment scripts, and cached summary results.

## Repository layout

```
src/triad/
  model.py         three-view latent-state EM
  graded.py        continuous-activation variant
  baselines.py     condition-only, report-only, two-head, noise-robust, crowd models
  evaluation.py    dataset loading, leave-one-subject-out driver, metrics
  features.py      window features for WESAD and SenseCobot
  data/            builders for data/processed/*_windows.csv
scripts/
  run_experiments.py   leave-one-subject-out benchmark grid
  semi_synthetic.py    study with a known latent state
  smoke.py             short sanity check
data/processed/        60 s window features and questionnaires
results/summary.json
results/semi_synthetic_*.json
```

## Datasets

| Dataset | Source | Licence | What we ship |
|---|---|---|---|
| MultiPhysio-HRC | Bussolan et al., *Robotics* 14(12):184, 2025 (Zenodo) | research use | released 60 s features, STAI-Y1 / NASA-TLX / SAM |
| WESAD | Schmidt et al., ICMI 2018 | research use | RespiBAN chest signals, 37 features, STAI-6 / PANAS / SAM |
| SenseCobot | Borghi et al., HRI 2024 (Zenodo 10.5281/zenodo.8363762) | CC-BY 4.0 | Shimmer ECG/GSR, E4, AFFDEX, 65 features, NASA-TLX items |

Raw recordings are not redistributed. `data/processed/*_windows.csv` are derived windows and are enough to rerun the experiments. To rebuild them from the original archives:

```powershell
$env:TRIAD_MPHRC_DIR      = "<path>\MultiPhysio-HRC\features"
$env:TRIAD_WESAD_DIR      = "<path>\WESAD"
$env:TRIAD_SENSECOBOT_DIR = "<path>\SenseCobot"
python -m triad.data.mphrc
python -m triad.data.wesad
python -m triad.data.sensecobot
```

Unset, the builders look under `data/raw/<corpus>/`.

## Reproduce the experiments

```powershell
pip install -r requirements.txt
$env:PYTHONPATH = "src"

python scripts/run_experiments.py --datasets mphrc wesad sensecobot mphrc_all --families lr --level task --qs all
python scripts/semi_synthetic.py --mode uniform --reps 3
python scripts/semi_synthetic.py --mode structured --reps 5
```

Runs are cached under `results/runs/<dataset>/<questionnaire>/<level>/<family>/`. `--force` recomputes.

## Use TRIAD on your own data

```python
from triad.model import TRIAD
from sklearn.linear_model import LogisticRegression

m = TRIAD(clf=LogisticRegression(C=0.1, max_iter=5000))
m.fit(X, cond, design, Q, None, subj)
scores = m.predict_logit(X_new)
m.pi_
m.label_noise(R)
```

`X` is an `n x d` feature matrix, `cond` are condition names, `design` is the intended 0/1/−1 label, `Q` is an `n x m` questionnaire matrix, and `subj` are participant ids.

Key options: `pi_prior` (default 20), `tau` (default 1), `n_iter_x` (default 16), `anchor` / `anchor_tol` (report-validity constraint, on / 0.005), `cross_fit` / `n_folds` (on / 5).
