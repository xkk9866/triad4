"""Assemble the final resubmission package in dist/resubmission_final/.

    python scripts/package_final.py
"""
import os
import shutil
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
P = os.path.join(ROOT, "paper")
OUT = os.path.join(ROOT, "dist", "resubmission_final")
os.makedirs(OUT, exist_ok=True)
shutil.copyfile(os.path.join(P, "main.pdf"), os.path.join(OUT, "9574_revised_clean.pdf"))
shutil.copyfile(os.path.join(P, "response.pdf"), os.path.join(OUT, "9574_response_letter.pdf"))
shutil.copyfile(os.path.join(P, "supplement.pdf"), os.path.join(OUT, "9574_supplement.pdf"))
shutil.copyfile(os.path.join(P, "main_diff.pdf"), os.path.join(OUT, "9574_revised_tracked_changes.pdf"))

# LaTeX source
with zipfile.ZipFile(os.path.join(OUT, "9574_source.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for base, _, files in os.walk(P):
        for f in files:
            if f.endswith((".tex", ".bib", ".bbl", ".pdf", ".sh")) and not f.startswith(("response", "main_diff")):
                full = os.path.join(base, f)
                rel = os.path.relpath(full, P)
                if rel in ("main.pdf", "supplement.pdf"):
                    continue
                z.write(full, os.path.join("source", rel))

# code, processed features and every per-run result behind the revised paper
CODE = ["src/triad/__init__.py", "src/triad/model.py", "src/triad/itriad.py", "src/triad/baselines.py",
        "src/triad/evaluation.py", "src/triad/net.py", "src/triad/latent.py", "src/triad/triad.py", "src/triad/two_visit.py",
        "src/triad/graded.py", "src/triad/remodel.py",
        "scripts/revision_grid.py", "scripts/revision_tables.py", "scripts/revision_figures.py", "scripts/revision_semisynth.py",
        "scripts/revision_extras.py", "scripts/semi_synthetic.py", "scripts/sensitivity_violations.py", "scripts/intent_flip.py",
        "scripts/corruption.py", "scripts/run_neural.py", "scripts/run_experiments.py", "scripts/figstyle.py",
        "requirements.txt"]
RESULTS = ["results/revision_summary.json", "results/revision_semisynth_s0.json", "results/revision_sensitivity_s0.json",
           "results/revision_extras.json", "results/intent_flip_rev_lr.json"]
DATA = ["data/processed/mphrc_windows.csv", "data/processed/wesad_windows.csv", "data/processed/sensecobot_windows.csv",
        "data/processed/swell_windows.csv", "data/processed/wdd_windows.csv", "data/processed/case_windows.csv",
        "data/processed/cogload_windows.csv"]
with zipfile.ZipFile(os.path.join(OUT, "9574_supplementary.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for f in CODE + RESULTS + DATA:
        full = os.path.join(ROOT, f)
        if os.path.exists(full):
            z.write(full, os.path.join("triad", f))
    runs = os.path.join(ROOT, "results", "runs")
    for base, _, files in os.walk(runs):
        for f in files:
            if f.endswith("_s0.json") or f.endswith("_s0.npz"):
                full = os.path.join(base, f)
                z.write(full, os.path.join("triad", os.path.relpath(full, ROOT)))
    z.writestr("triad/README.md", (
        "# TRIAD: code and results of the revised CHI 2027 submission 9574\n\n"
        "Every number in the revised manuscript is produced from the files in this archive (seed 0).\n\n"
        "1. `python scripts/revision_grid.py --block main trees ablation rest extra` (and `--datasets sensecobot --q q_nasaA`)\n"
        "2. `python scripts/run_neural.py --archs resnet crnn tfm --methods cond report twohead ds raykar itriad --gpus 0`\n"
        "3. `python scripts/revision_semisynth.py`; `python scripts/sensitivity_violations.py --methods cond report twohead "
        "filter ds raykar condmean triadem itriad --seed 0 --out results/revision_sensitivity_s0.json`\n"
        "4. `python scripts/intent_flip.py`; `python scripts/revision_extras.py`\n"
        "5. `python scripts/revision_tables.py`; `python scripts/revision_figures.py`\n\n"
        "The estimator of the paper is `itriad` (src/triad/itriad.py); `results/runs/<dataset>/<questionnaire>/<level>/<family>/"
        "<method>_s0.{json,npz}` hold the per-session LOSO scores of every method.\n"))
print("package written to", OUT)
for f in sorted(os.listdir(OUT)):
    print(f, os.path.getsize(os.path.join(OUT, f)))
