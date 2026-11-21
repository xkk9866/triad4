"""CogLoad (Gjoreski et al., Applied Sciences 2020): 23 participants, six cognitive tasks at three difficulty levels.

Each participant solved six primary tasks (Gestalt completion, hidden pattern, finding A's, number comparison,
pursuit, scattered X's), each in an easy, a medium and a difficult variation, and filled the NASA-TLX after every
variation, while a Microsoft Band recorded heart rate, RR intervals, skin conductance, skin temperature and
acceleration (released at 1 Hz).  Rest periods carry no questionnaire; they are kept for the label-free
per-participant normalisation and dropped from the analysis, like the video baseline of SenseCobot.

Every condition is one task at one difficulty, so the three variations of a task are the same activity at three
doses.  Design intent follows the difficulty: easy = 0, medium = -1 (no stated intent), difficult = 1.

    TRIAD_COGLOAD_DIR=/path/to/CogDatasets/CogLoad1 python -m triad.data.cogload
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from triad.data import raw_path
from triad.features import basic_stats, eda_features, hrv_features

ROOT = raw_path("TRIAD_COGLOAD_DIR", "CogDatasets", "CogLoad1")
PROC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "processed"))
WIN = 30
TLX = {"TLX_mean": "q_tlx", "TLX_mental_demand": "q_mental", "TLX_physical_demand": "q_physical",
       "TLX_temporal_demand": "q_temporal", "TLX_performance": "q_performance", "TLX_effort": "q_effort",
       "TLX_frustration": "q_frustration"}
LEVEL = {"0": "easy", "1": "medium", "2": "hard"}
INTENT = {"easy": 0, "medium": -1, "hard": 1}


def window_features(seg):
    f = {}
    f.update(basic_stats(seg["hr"].to_numpy(float), "hr"))
    f.update(eda_features(seg["gsr"].to_numpy(float), 1.0, prefix="gsr"))
    f.update(basic_stats(seg["temperature"].to_numpy(float), "temp"))
    rr = seg["rr"].to_numpy(float)
    rr = rr[np.isfinite(rr) & (rr > 0.3) & (rr < 2.0)]
    f.update(hrv_features(rr, np.cumsum(rr), WIN, prefix="rr"))
    acc = seg[["band_ax", "band_ay", "band_az"]].to_numpy(float)
    mag = np.linalg.norm(acc, axis=1)
    f.update(basic_stats(mag, "acc_mag"))
    return f


def build(verbose=True):
    folder = Path(ROOT)
    files = sorted(f for f in [*(folder / "train" / "raw").glob("*_sensors.csv"),
                               *(folder / "test").glob("*_sensors_test.csv")] if f.name != "merged_sensors.csv")
    if not files:
        raise FileNotFoundError(f"No individual CogLoad recordings in {folder}")
    rows = []
    participants = set()
    for fp in files:
        sid = fp.name.split("_sensors", 1)[0]
        d = pd.read_csv(fp, dtype={"user_id": str})
        if sid in participants or d.empty or not d["user_id"].eq(sid).all():
            raise ValueError(f"Expected one recording for participant {sid} in {fp.name}")
        participants.add(sid)
        timestamps = d.timestamp.to_numpy(dtype=np.int64)
        if np.any(np.diff(timestamps) <= 0):
            raise ValueError(f"Non-increasing source timestamps in {fp.name}")
        lev = d["level"].astype(str).str.strip()
        task = d["task"].astype(str).str.strip()
        key = (task + "|" + lev).to_numpy()
        # Discard incomplete windows across acquisition breaks in the nominal 1 Hz stream.
        breaks = (key[1:] != key[:-1]) | (np.diff(timestamps) > 2000)
        run = np.concatenate([[0], np.cumsum(breaks)])
        origin = {}
        for r in np.unique(run):
            seg = d[run == r]
            t, l = task[seg.index[0]], lev[seg.index[0]]
            if l in LEVEL and float(seg["TLX_mean"].iloc[0]) >= 0:
                cond = f"{t}-{LEVEL[l]}"
                design = INTENT[LEVEL[l]]
                q = {v: float(seg[k].iloc[0]) for k, v in TLX.items()}
            elif l == "rest":
                cond, design = "rest", 0
                q = {v: np.nan for v in TLX.values()}
            else:
                continue
            start = origin.setdefault(cond, int(seg.timestamp.iloc[0]))
            sess = f"{sid}_{cond}"
            for k in range(len(seg) // WIN):
                w = seg.iloc[k * WIN:(k + 1) * WIN]
                rows.append(dict(dataset="cogload", subject=sid, session=sess, condition=cond, design=design,
                                 win_start=(int(w.timestamp.iloc[0]) - start) / 1000., **q, **window_features(w)))
    df = pd.DataFrame(rows)
    os.makedirs(PROC, exist_ok=True)
    if df.duplicated(["session", "win_start"]).any() or df.groupby("session")[list(TLX.values())].nunique().gt(1).any().any():
        raise ValueError("Inconsistent window times or reports for a CogLoad session")
    with NamedTemporaryFile(dir=PROC, suffix=".csv", delete=False, mode="w", newline="", encoding="utf8") as temp:
        df.to_csv(temp, index=False)
    os.replace(temp.name, os.path.join(PROC, "cogload_windows.csv"))
    if verbose:
        print("windows", df.shape, "sessions", df["session"].nunique(), "subjects", df["subject"].nunique())
        g = df.groupby("condition").agg(sessions=("session", "nunique"), windows=("session", "size"), tlx=("q_tlx", "mean"),
                                        mental=("q_mental", "mean"), frustration=("q_frustration", "mean"))
        print(g.to_string())
    return df


if __name__ == "__main__":
    build()
