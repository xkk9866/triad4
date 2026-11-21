# TRIAD

Triangulating design conditions, self-reports and physiology in wearable stress sensing.

**Code:** https://github.com/xkk9866/triad4

A wearable stress study records two accounts of every session: the condition the experimenter assigned and the
participant's self-report. TRIAD treats the condition as an instrument whose manipulation efficacy is estimated, the
report as a measurement with a person-specific baseline, and physiology as a cross-fitted third measurement constrained
by agreement with the reports. Its deployed detector reads physiology alone: it estimates which condition a recording
resembles (an intent tree whose stressor-versus-calm factor is the condition-only classifier), converts that into the
probability of the state through the estimated efficacies, and adds within-condition physiology with a weight
calibrated on the reports. Without a gold standard, the fit also returns each condition's efficacy, the noise of both
labels, the ceiling that noise places on any detector, and how much state information physiology carries within a task.

## Repository layout

```
src/triad/
  itriad.py        TRIAD of the revised paper: latent-state posterior + instrument-marginalised detector
  model.py         three-view latent-state EM (posterior, report-validity constraint, cross-fitting)
  latent.py        report likelihoods            two_visit.py  repeated-visit report likelihood
  baselines.py     B1-B9: condition-only, report-only, regression, two-head, noise-robust MLPs,
                   agreement filter, Dawid-Skene, Raykar, condition-mean report
  net.py           temporal networks (ResNet-1D, CNN-BiGRU, CNN-Transformer) and the TRIAD network head
  evaluation.py    dataset loading, leave-one-subject-out driver, metrics, method registry
  graded.py, remodel.py, triad.py   variants used by ablations and the first-submission detector
  data/            builders of data/processed/*_windows.csv from the original archives
scripts/
  revision_grid.py         LOSO grid: --block main | trees | ablation | rest | extra
  run_neural.py            temporal networks on raw 60 s windows (GPU)
  revision_semisynth.py    semi-synthetic studies with a known state (teacher and injection generators)
  sensitivity_violations.py  violated assumptions (demand, correlated error, task physiology, held-out error)
  intent_flip.py           manipulation-failure stress test (one condition's intent inverted at a time)
  revision_extras.py       variance decomposition, efficacy bootstrap, ranking fidelity
  revision_tables.py       every table and statistic of the paper -> paper/tables, results/revision_summary.json
  revision_figures.py      every figure -> paper/figures
  package_final.py         resubmission package -> dist/resubmission_final
data/processed/            60 s window features and questionnaires of the seven corpora
results/
  runs/                    per-session LOSO scores of every method (seed 0)
  revision_summary.json    all numbers of the tables
  revision_semisynth_s0.json, revision_sensitivity_s0.json, intent_flip_rev_lr.json, revision_extras.json
paper/                     revised manuscript, supplement, response letter, tracked-changes version (round1/ = first submission)
```

## Datasets

| Dataset | Source | What we ship |
|---|---|---|
| MultiPhysio-HRC | Bussolan et al., *Robotics* 14(12):184, 2025 | released 60 s features, STAI-Y1 / NASA-TLX / SAM |
| WESAD | Schmidt et al., ICMI 2018 | RespiBAN chest features, STAI-6 / PANAS / SAM |
| SenseCobot | Borghi et al., HRI 2024 | Shimmer ECG/GSR and E4 features, NASA-TLX |
| SWELL-KW, Stress-and-Exercise, CASE, CogLoad | see the paper, Section 5.1 | window features and ratings |

Raw recordings are not redistributed; the builders in `src/triad/data/` recreate the window files from the original
archives (environment variables `TRIAD_<CORPUS>_DIR`, default `data/raw/<corpus>/`).

## Reproduce the paper

```powershell
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python scripts/revision_grid.py --block main trees ablation rest extra
python scripts/revision_grid.py --block main trees --datasets sensecobot --q q_nasaA
python scripts/run_neural.py --archs resnet crnn tfm --methods cond report twohead ds raykar itriad --gpus 0
python scripts/revision_semisynth.py
python scripts/sensitivity_violations.py --methods cond report twohead filter ds raykar condmean triadem itriad --seed 0 --out results/revision_sensitivity_s0.json
python scripts/intent_flip.py
python scripts/revision_extras.py
python scripts/revision_tables.py
python scripts/revision_figures.py
```

All results use seed 0 and leave-one-subject-out evaluation. Runs are cached under
`results/runs/<dataset>/<questionnaire>/<level>/<family>/<method>_s0.{json,npz}`; `--force` recomputes.

## Use TRIAD on your own data

```python
from triad.itriad import InstrumentTriad

m = InstrumentTriad()                      # logistic heads; FamilyPhysiology(proto) for tree ensembles
m.fit(X, cond, design, Q, None, subj)      # X: n x d features; cond: condition ids; design: 1 / 0 / -1 intent
p = m.predict_proba(X_new)                 # P(state | physiology) for new sessions
m.pi_                                      # manipulation efficacy per condition
m.eta_                                     # how much within-condition physiology the reports corroborate
m.gamma_                                   # posterior of the training sessions
```
