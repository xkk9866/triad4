"""Ablation table: GATE and its variants on the real corpora (instrument rotation) and on the benchmark.
Writes results/gate/ablation.json and paper_gate/tables/ablation.tex."""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402

import gate_eval  # noqa: E402

VARIANTS = [
    ("GATE", "GATE (full)"),
    ("GATE-insgate", "gate fitted in sample (no cross-fitting)"),
    ("GATE-flat", "flat gate instead of the intent tree"),
    ("GATE-nogate", "no gate at deployment"),
    ("GATE-nonorm", "evidence not normalised within condition"),
    ("GATE-noev", "no within-condition evidence ($\\eta=0$)"),
    ("GATE-fixed", "efficacies as fixed effects (no hierarchy)"),
    ("GATE-noanchor", "intent means not anchored"),
    ("GATE-binary", "binarised report instead of the Gaussian model"),
    ("GATE-allpriors", "unit-scale priors on all hyperparameters"),
    ("GATE-both", "+ report-trained evidence channel (cross-fitted)"),
]
HELD = ["mphrc", "mphrc_all", "wesad", "sensecobot", "swell", "cogload"]


def main():
    names = [v for v, _ in VARIANTS]
    r = gate_eval.main(methods=names, out="ablation_real.json", B=0)
    s = json.load(open(os.path.join(ROOT, "results", "gate", "synth_fmnist.json")))
    extra = os.path.join(ROOT, "results", "gate", "shards", "synth_fmnist_abl2.json")   # merged already; kept for reruns
    if os.path.exists(extra):
        for k, v in json.load(open(extra)).items():
            s.setdefault(k, {}).update(v)
    rows, out = [], {}
    for v, lab in VARIANTS:
        h = [r[d]["agg"][v]["H"] for d in HELD]
        fa = r["mphrc_all"]["agg"][v]["H"]
        cells = [k for k in s if v in s[k]]
        syn = float(np.mean([s[k][v]["auc"] for k in cells])) if len(cells) == len(s) else None
        sf = [k for k in cells if not k.startswith("g0.0") and not k.split("_")[1] == "f0"]
        synf = float(np.mean([s[k][v]["auc"] for k in sf])) if syn is not None else None
        out[v] = dict(heldout=float(np.mean(h)), failed=fa, synth=syn, synth_failed=synf)
        rows.append((lab, out[v]))
    json.dump(out, open(os.path.join(ROOT, "results", "gate", "ablation.json"), "w"), indent=1)
    f = lambda x: ("{:.3f}".format(x)).replace("-", "$-$")
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Variant & Held-out (6 settings) & Failed design & Benchmark (all) & Benchmark (failed, $\\gamma>0$) \\\\",
             "\\midrule"]
    for k, (lab, v) in enumerate(rows):
        if v["synth"] is None:
            raise ValueError(f"benchmark missing for {lab}")
        lines.append(f"{lab} & {f(v['heldout'])} & {f(v['failed'])} & {f(v['synth'])} & {f(v['synth_failed'])} \\\\")
        if k == 0:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(ROOT, "paper_gate", "tables", "ablation.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    for v, x in out.items():
        print(v, x)


if __name__ == "__main__":
    main()
