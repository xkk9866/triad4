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

# LaTeX source of the revised manuscript and supplement: only the tables and figures they actually use
import glob
import re
USED, FIGS = set(), set()
for fn in [os.path.join(P, "main.tex"), os.path.join(P, "supplement.tex")] + glob.glob(os.path.join(P, "sections", "*.tex")):
    src = open(fn, encoding="utf-8").read()
    USED |= set(re.findall(r"\\input\{tables/([A-Za-z0-9_]+)\}", src))
    FIGS |= set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}", src))
with zipfile.ZipFile(os.path.join(OUT, "9574_source.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for base, _, files in os.walk(P):
        rel_dir = os.path.relpath(base, P).replace(os.sep, "/")
        if rel_dir.split("/")[0] in ("round1", "ccfa-review-reports", "CHI_template"):
            continue
        for f in files:
            if f.endswith((".tex", ".bib", ".bbl", ".pdf", ".sh")) and not f.startswith(("response", "main_diff")):
                full = os.path.join(base, f)
                rel = os.path.relpath(full, P)
                if rel_dir == "." and f.endswith(".pdf"):
                    continue
                if rel_dir == "tables" and f[:-4] not in USED:
                    continue
                if rel_dir.split("/")[0] == "figures" and os.path.relpath(full, os.path.join(P, "figures")).replace(os.sep, "/") not in FIGS:
                    continue
                if rel == "build.sh":
                    with open(full, encoding="utf-8") as script:
                        z.writestr("source/build.sh", script.read())
                    continue
                if rel == "refs.bib":   # only the entries the manuscript and the supplement cite
                    cited = set()
                    for aux in ("main.aux", "supplement.aux"):
                        for m in re.findall(r"\\citation\{([^}]*)\}", open(os.path.join(P, aux), encoding="utf-8").read()):
                            cited |= {k.strip() for k in m.split(",")}
                    bib = open(full, encoding="utf-8").read()
                    entries = re.split(r"(?=^@)", bib, flags=re.M)
                    keep = [e for e in entries if not e.startswith("@") or
                            (re.match(r"@\w+\{([^,]+),", e) and re.match(r"@\w+\{([^,]+),", e).group(1).strip() in cited)]
                    z.writestr(os.path.join("source", rel), "".join(keep))
                    continue
                z.write(full, os.path.join("source", rel))

# code and the result summaries behind the revised paper (no processed features or per-session scores)
CODE = ["src/triad/__init__.py", "src/triad/model.py", "src/triad/itriad.py", "src/triad/baselines.py",
        "src/triad/evaluation.py", "src/triad/net.py", "src/triad/features.py", "src/triad/data/__init__.py",
        "src/triad/data/loadx.py", "src/triad/data/epistress.py",
        "scripts/revision_grid.py", "scripts/revision_tables.py", "scripts/revision_figures.py", "scripts/result_figures.py", "scripts/revision_semisynth.py",
        "scripts/revision_extras.py", "scripts/semi_synthetic.py", "scripts/sensitivity_violations.py", "scripts/intent_flip.py",
        "scripts/corruption.py", "scripts/run_neural.py", "scripts/figstyle.py", "scripts/replicates.py", "scripts/discriminant.py",
        "scripts/heldout_pooled.py", "scripts/review3.py", "scripts/table_layout.py", "scripts/figures_svg.py", "scripts/review4.py",
        "scripts/construct_generalise.py", "scripts/orthogonal.py", "scripts/original_labels.py", "requirements.txt"]
RESULTS = (["results/revision_summary.json", "results/revision_extras.json", "results/intent_flip_rev_lr.json",
            "results/discriminant.json", "results/heldout_pooled.json",
            "results/review3.json", "results/review3_intent.json", "results/table_layout.json", "results/review4.json",
            "results/construct_generalise.json", "results/orthogonal.json", "results/original_labels.json"]
           + [f"results/revision_{n}_s{r}.json" for n in ("semisynth", "sensitivity") for r in (0, 1, 2)])
with zipfile.ZipFile(os.path.join(OUT, "9574_supplementary.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for f in CODE + RESULTS:
        full = os.path.join(ROOT, f)
        if os.path.exists(full):
            z.write(full, os.path.join("triad", f))
    z.writestr("triad/README.md", (
        "# TRIAD: code and result summaries of the revised CHI 2027 submission 9574\n\n"
        "This archive contains the code of TRIAD and of the comparison, and the result summaries behind the tables of the "
        "revised manuscript and its supplement. The processed feature files and the per-session scores are not "
        "distributed. TRIAD is "
        "compared with the two labelling conventions (condition-only and report-only training) and the published "
        "baselines GCE, SCE, forward correction, co-teaching, ANL-CE, CE_eps+MAE and JAL-CE (`mlp_*`), confident "
        "learning (`cl`), SimiFeat and Raykar et al. Table 3 also reports task lookup (A) and lookup plus "
        "within-task residual regression (B) on the full industrial protocol. Their external-run point estimates "
        "are stored under `industrial_task_baselines` in `results/revision_summary.json`. "
        "`itriad+<flag>` are TRIAD's ablations. Logistic regression and gradient "
        "boosting are deterministic at these sample sizes (seed 0); random forests, temporal networks and MLPs use seeds "
        "0-2, and the semi-synthetic and sensitivity studies three replicates per cell.\n\n"
        "1. `python scripts/revision_grid.py --block main trees ablation rest extra --seeds 0 1 2` (and `--datasets sensecobot --q q_nasaA`)\n"
        "2. `python scripts/run_neural.py --archs resnet crnn tfm --methods cond report raykar itriad --gpus 0 --seed <s>`, s = 0, 1, 2\n"
        "   The published baselines run in every block of revision_grid.py\n"
        "3. `python scripts/revision_semisynth.py --rep <r>`; `python scripts/sensitivity_violations.py --seed <r> "
        "--out results/revision_sensitivity_s<r>.json`, r = 0, 1, 2\n"
        "4. `python scripts/intent_flip.py`; `python scripts/revision_extras.py`; `python scripts/discriminant.py` (then `python scripts/discriminant.py ablation`); `python scripts/heldout_pooled.py pooled bound scale ni sens tables`; `python scripts/revision_grid.py --block nointent calib` (and `--block calib --datasets sensecobot --q q_nasaA`); `python src/triad/data/loadx.py` (LOADX from Zenodo 24091328 into data/raw/loadx/LOADX_Dataset_clean); `python scripts/revision_grid.py --block main trees --datasets loadx loadx_task loadx_ni epistress` (EPIStress: `python src/triad/data/epistress.py` under pandas >= 3); `python scripts/review3.py`; `python scripts/review4.py runs audit detector fpr efficacy ceiling pooling regime tables`; `python scripts/construct_generalise.py runs constructs mtmm crossstudy persons tables`; `python scripts/revision_grid.py --block original --seeds 0 1 2` then `python scripts/original_labels.py`; `python scripts/revision_grid.py --block extra --datasets swell wdd --methods itriad+eta0`; `python scripts/orthogonal.py` (needs the WDD cycling windows, data/processed/wdd_exercise_windows.csv, not distributed)\n"
        "5. `python scripts/revision_tables.py`; `python scripts/table_layout.py`; `python scripts/revision_figures.py`; `python scripts/result_figures.py`\n\n"
        "TRIAD is `itriad` (src/triad/itriad.py). The scripts expect the processed features under data/processed and "
        "write per-session scores under results/runs.\n"))
print("package written to", OUT)
for f in sorted(os.listdir(OUT)):
    print(f, os.path.getsize(os.path.join(OUT, f)))
