"""Replicates of the semi-synthetic and sensitivity studies, averaged cell by cell.

results/<name>_s<r>.json holds replicate r (generator seeds offset by 1000 r).  load(name) returns one row per cell and
method with every numeric field averaged over the replicates (plus <field>_sd) and dictionaries averaged key by key.
"""
import glob
import json
import os
import re

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KEYS = {"revision_semisynth": ("gen", "pi_fail", "eps_C", "delta", "eps_R", "method"),
        "revision_sensitivity": ("kind", "level", "eps_R", "method")}


def load(name):
    by = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results", f"{name}_s[0-9].json"))):
        for r in json.load(open(f)):
            by.setdefault(tuple(r.get(k) for k in KEYS[name]), []).append(r)
    out = []
    for key, rs in by.items():
        row = dict(zip(KEYS[name], key), n_rep=len(rs))
        for f, v0 in rs[0].items():
            if f in row or f == "rep":
                continue
            vals = [r.get(f) for r in rs]
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                row[f] = float(np.mean(vals))
                row[f + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            elif all(isinstance(v, dict) for v in vals):
                row[f] = {k: float(np.mean([v[k] for v in vals if k in v])) for k in v0}
            else:
                row[f] = v0
        out.append(row)
    return out
