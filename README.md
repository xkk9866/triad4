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
  itriad.py        TRIAD: latent-state posterior + instrument-marginalised detector
  model.py         three-view latent-state EM (posterior, report-validity constraint, cross-fitting)
  baselines.py     published baselines: condition-only and report-only training, noise-robust MLPs (GCE, SCE,
                   forward correction, co-teaching, ANL-CE, CE_eps+MAE, JAL-CE), confident learning, SimiFeat,
                   Raykar et al.
  net.py           temporal networks (ResNet-1D, CNN-BiGRU, CNN-Transformer) and the TRIAD network head
  evaluation.py    dataset loading, leave-one-subject-out driver, metrics, method registry
  data/            builders of data/processed/*_windows.csv from the original archives
scripts/
  revision_grid.py         LOSO grid: --block main | trees | ablation | rest | extra
  run_neural.py            temporal networks on raw 60 s windows (GPU)
  revision_semisynth.py    semi-synthetic studies with a known state (teacher and injection generators)
  sensitivity_violations.py  violated assumptions (demand, correlated error, task physiology, held-out error)
  intent_flip.py           manipulation-failure stress test (one condition's intent inverted at a time)
  revision_extras.py       variance decomposition, efficacy bootstrap, ranking fidelity
  revision_tables.py       tables and statistics of the paper -> paper/tables, results/revision_summary.json
  table_layout.py, heldout_pooled.py, review3.py, review4.py   further tables and analyses of the paper and supplement
  revision_figures.py      every figure -> paper/figures
  replicates.py            averages the semi-synthetic and sensitivity replicates cell by cell
  discriminant.py          convergent / discriminant validity: what each detector measures (anxiety vs physical demand)
  construct_generalise.py  construct map, training on other constructs, prediction intervals for a new protocol, per-person gains
  package_final.py         resubmission package -> dist/resubmission_final
data/processed/            60 s window features and questionnaires of the nine corpora
results/
  runs/                    per-session LOSO scores of every method (<method>_s<seed>)
  revision_summary.json    all numbers of the tables
  revision_semisynth_s{0,1,2}.json, revision_sensitivity_s{0,1,2}.json   three replicates per cell
  intent_flip_rev_lr.json, revision_extras.json, discriminant.json, construct_generalise.json
paper/                     revised manuscript, supplement, response letter, tracked-changes version (round1/ = first submission)
```

## Datasets

| Dataset | Source | What we ship |
|---|---|---|
| MultiPhysio-HRC | Bussolan et al., *Robotics* 14(12):184, 2025 | released 60 s features, STAI-Y1 / NASA-TLX / SAM |
| WESAD | Schmidt et al., ICMI 2018 | RespiBAN chest features, STAI-6 / PANAS / SAM |
| SenseCobot | Borghi et al., HRI 2024 | Shimmer ECG/GSR and E4 features, NASA-TLX |
| SWELL-KW, Stress-and-Exercise, CASE, CogLoad, LOADX, EPIStress | see the paper, Section 5.1 and the supplement | window features and ratings |

Raw recordings are not redistributed; the builders in `src/triad/data/` recreate the window files from the original
archives (environment variables `TRIAD_<CORPUS>_DIR`, default `data/raw/<corpus>/`).

## Reproduce the paper

```powershell
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python scripts/revision_grid.py --block main trees ablation rest extra --seeds 0 1 2
python scripts/revision_grid.py --block main trees --datasets sensecobot --q q_nasaA --seeds 0 1 2
foreach ($s in 0, 1, 2) {
  python scripts/run_neural.py --archs resnet crnn tfm --methods cond report raykar itriad --gpus 0 --seed $s
  python scripts/revision_semisynth.py --rep $s
  python scripts/sensitivity_violations.py --seed $s --out results/revision_sensitivity_s$s.json
}
python scripts/intent_flip.py
python scripts/revision_extras.py
python scripts/discriminant.py
python scripts/discriminant.py ablation
python scripts/heldout_pooled.py pooled bound scale ni sens tables
python scripts/review3.py
python scripts/review4.py runs audit detector fpr efficacy ceiling pooling regime tables
python scripts/construct_generalise.py runs constructs mtmm crossstudy persons tables
python scripts/revision_tables.py
python scripts/table_layout.py
python scripts/revision_figures.py
```

All results use leave-one-subject-out evaluation. Logistic regression and gradient boosting are deterministic at these
sample sizes (seed 0); random forests, the MLP baselines and the temporal networks are reported as the mean over seeds
0-2, and the semi-synthetic and sensitivity studies as the mean of three replicates per cell. Runs are cached under
`results/runs/<dataset>/<questionnaire>/<level>/<family>/<method>_s<seed>.{json,npz}`; `--force` recomputes.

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
