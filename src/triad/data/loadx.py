"""LOADX (Zenodo 24091328, CC BY 4.0): 20 participants, 16 conditions of 90 s each.

Conditions: rest; three cognitive tasks (backward counting by seven, 2-back, Stroop); three physical tasks
(shoulder flexion-extension = task1, marching in place = task2, squats = task3); and the nine cognitive x physical
dual tasks.  After every condition the participant rated NASA-TLX Mental Demand (MD) and Physical Demand (PD).

Wearable streams in Sxx.csv: heart rate (hr), inter-beat interval (ibi), respiration rate (rr) and galvanic skin
response (gsr, 30 Hz), plus accelerometry when present.  The contactless camera skeleton is not used, so the inputs
are wearable physiology only.

Design coding (column `design`, consumed by triad.evaluation):
  `cog` : intent of a mental-load study, cognitive and dual tasks = 1, rest and physical-only tasks = 0
  `task`: task-versus-rest coding of a generic workload study, every task = 1, rest = 0
The physical-only tasks are therefore load in the task-versus-rest coding and not in the cognitive one; their
reported mental demand tells which coding tracks the state.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from triad.data import raw_path
from triad.features import acc_features, basic_stats, eda_features, hrv_features, sliding_windows

COG = {"conta_indietro": "count", "n_back": "nback", "stroop": "stroop"}
PHY = {"task1": "shoulder", "task2": "march", "task3": "squat"}


def parse_task(t):
    t = str(t).strip()
    if t == "rest":
        return "rest", None, None
    parts = [p.strip() for p in t.split(",")]
    cog = next((COG[p] for p in parts if p in COG), None)
    phy = next((PHY[p] for p in parts if p in PHY), None)
    name = "+".join([x for x in (cog, phy) if x])
    return name, cog, phy


def read_main(path):
    for sep in (";", ",", "\t"):
        df = pd.read_csv(path, sep=sep, low_memory=False)
        df.columns = df.columns.astype(str).str.strip()
        if {"time", "curr_id"}.issubset(df.columns):
            return df
    raise ValueError(path)


def read_nasa(path):
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    tcol = next(c for c in df.columns if c.lower() in ("task", "curr_id", "condition"))
    md = next(c for c in df.columns if "MD" in c.upper() or "MENTAL" in c.upper())
    pd_ = next(c for c in df.columns if ("PD" in c.upper() and c != md) or "PHYSICAL" in c.upper())
    return {str(r[tcol]).strip(): (float(r[md]), float(r[pd_])) for _, r in df.iterrows()}


def build(root=None, out=None, win=30.0, step=15.0, verbose=True):
    root = root or raw_path("TRIAD_LOADX_DIR", "loadx", "LOADX_Dataset_clean")
    rows = []
    for folder in sorted(glob.glob(os.path.join(root, "S[0-9][0-9]"))):
        sid = os.path.basename(folder)
        df = read_main(os.path.join(folder, f"{sid}.csv"))
        nasa = read_nasa(os.path.join(folder, f"{sid}_nasa.xlsx"))
        for c in ("time", "gsr", "rr", "hr", "ibi"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        acc_cols = [c for c in df.columns if c.lower().startswith("acc")][:3]
        for c in acc_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        for task, g in df.groupby("curr_id", sort=False):
            name, cog, phy = parse_task(task)
            if str(task).strip() not in nasa:
                continue
            md, pdm = nasa[str(task).strip()]
            t = g["time"].to_numpy(float)
            t0, t1 = np.nanmin(t), np.nanmax(t)
            wins = list(sliding_windows(t0, t1, win, step)) if t1 - t0 >= win else [(t0, t1)]
            # beat series from the released inter-beat intervals (ms or s)
            ibi = g["ibi"].to_numpy(float)
            okb = np.isfinite(ibi) & (ibi > 0)
            ib, tb = ibi[okb], t[okb]
            if len(ib) and np.nanmedian(ib) > 10:  # milliseconds
                ib = ib / 1000.0
            if len(ib) > 1:  # one value per beat
                keep = np.r_[True, np.diff(ib) != 0]
                ib, tb = ib[keep], tb[keep]
            for ws, we in wins:
                m = (t >= ws) & (t < we)
                w = g[m]
                f = {"dataset": "loadx", "subject": sid, "session": f"{sid}_{name}", "condition": name,
                     "design_cog": int(cog is not None), "design_task": int(name != "rest"),
                     "day": 1, "win_start": ws - t0, "q_md": md, "q_pd": pdm}
                mb = (tb >= ws) & (tb < we)
                f.update(hrv_features(ib[mb], tb[mb], win, prefix="ibi"))
                f.update(basic_stats(w["hr"].to_numpy(float), "hr"))
                f.update(basic_stats(w["rr"].to_numpy(float), "resp"))
                gx = w["gsr"].to_numpy(float)
                gx = gx[np.isfinite(gx)]
                f.update(eda_features(gx, 30.0, prefix="gsr"))
                if len(acc_cols) == 3:
                    f.update(acc_features(w[acc_cols].to_numpy(float), "acc"))
                rows.append(f)
        if verbose:
            print(sid, "sessions", df["curr_id"].nunique(), "acc" if acc_cols else "no-acc", flush=True)
    outdf = pd.DataFrame(rows)
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        outdf.to_csv(out, index=False)
        print("saved", out, outdf.shape)
    return outdf


if __name__ == "__main__":
    build(out=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "processed", "loadx_windows.csv")))
