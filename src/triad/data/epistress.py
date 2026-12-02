"""EPIStress (Zenodo 16407549, CC BY 4.0): people with epilepsy performing a relaxation video and four cognitive tasks
(arithmetic, N-back, Stroop, Sudoku), each at a designed easy and a designed hard level, in the laboratory.

After every condition the participant completed the six NASA-TLX items (0-100 sliders) and an affective slider
(valence, arousal).  The questionnaire responses are read from the PsychoPy log; the k-th questionnaire belongs to
the k-th completed condition (the relaxation video, then the tasks in the logged order, skipping tasks without
recordings).  Twelve participants have a PsychoPy log.

Physiology: the released 60-second Empatica E4 features (EDA: SCR peaks and amplitude, tonic and phasic level; PPG:
heart rate and HRV; skin temperature), 16 descriptors.  The released pickles need pandas >= 3 to load, so
`convert()` must run under pandas 3 and writes a plain CSV; `build()` then works with any pandas.

Design intent: relaxation video and easy levels = 0, hard levels = 1 (the difficulty manipulation).
Primary report: raw NASA-TLX (mean of six items, performance reversed); held-out: affective-slider arousal.
"""
from __future__ import annotations

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from triad.data import raw_path

MODS = ("EDA", "PPG", "TEMP")


def reports(root):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "ES*", "Lab", "Raw", "Psychopy", "Psychopy.csv"))):
        sid = re.search(r"(ES\d+)", f).group(1)
        df = pd.read_csv(f, low_memory=False)
        o = df["Order_of_tasks_for_this_experiment"].dropna().astype(str)
        order = re.findall(r"[a-z_]+_(?:easy|hard)", o.iloc[0]) if len(o) else []
        done = set(os.listdir(os.path.join(root, sid, "Lab", "Features")))
        conds = ["relaxation_video"] + [t for t in order if t in done]
        nasa = df[df["sliderQ1.response"].notna()]
        aff = df[df["sliderArousal.response"].notna()]
        if len(nasa) != len(conds) or len(aff) != len(conds):
            print("  skip", sid, len(nasa), len(aff), len(conds))
            continue
        for k, c in enumerate(conds):
            q = [float(nasa.iloc[k][f"sliderQ{j}.response"]) for j in range(1, 7)]
            q[3] = 100.0 - q[3]  # performance: the slider runs from failure to perfect
            rows.append(dict(subject=sid, condition=c, q_tlx=float(np.mean(q)), q_mental=q[0],
                             q_arousal=float(aff.iloc[k]["sliderArousal.response"]),
                             q_valence=float(aff.iloc[k]["sliderValence.response"])))
    return pd.DataFrame(rows)


def convert(root=None, out=None):
    """Run under pandas >= 3: window features of every condition with a questionnaire -> CSV."""
    root = root or raw_path("TRIAD_EPISTRESS_DIR", "epistress", "EPIStress")
    R = reports(root)
    rows = []
    for _, r in R.iterrows():
        parts = []
        for m in MODS:
            f = os.path.join(root, r["subject"], "Lab", "Features", r["condition"], f"{m}_features_60_sec.pickle")
            if os.path.exists(f):
                x = pd.read_pickle(f).reset_index(drop=True)
                parts.append(x.add_prefix(m.lower() + "_"))
        if not parts:
            continue
        n = min(len(p) for p in parts)
        X = pd.concat([p.iloc[:n] for p in parts], axis=1)
        X.insert(0, "win_start", np.arange(n, dtype=float))
        for k in ("subject", "condition", "q_tlx", "q_mental", "q_arousal", "q_valence"):
            X.insert(0, k, r[k])
        rows.append(X)
    df = pd.concat(rows, ignore_index=True)
    df["dataset"] = "epistress"
    df["session"] = df["subject"] + "_" + df["condition"]
    df["design"] = np.where(df["condition"].str.endswith("_hard"), 1, 0)
    if out:
        df.to_csv(out, index=False)
        print("saved", out, df.shape, df["subject"].nunique(), df["session"].nunique())
    return df


if __name__ == "__main__":
    convert(out=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "processed", "epistress_windows.csv")))
