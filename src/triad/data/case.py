"""CASE (Sharma et al., Scientific Data 2019): continuously annotated signals of emotion, 30 participants.

Every participant watched eight film clips (two amusing, two boring, two relaxing, two scary) separated by
two-minute blue screens, seated, while rating valence and arousal continuously with a joystick.  ECG, BVP, skin
conductance, respiration, skin temperature and three facial/shoulder EMG channels were recorded at 1000 Hz.

Every condition is the same activity (watching a screen), so the clips differ in the induced state and not in the
task.  A session is one clip (or one blue screen); its reports are the mean arousal and the mean valence over the
clip.  Design intent for the activated (high-arousal) state: scary and amusing = 1; boring, relaxing and blue
screens = 0.

    TRIAD_CASE_DIR=/path/to/CASE_full python -m triad.data.case
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import signal as sps

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from triad.data import raw_path
from triad.features import basic_stats, clean_rr, detect_rpeaks, eda_features, hrv_features

ROOT = raw_path("TRIAD_CASE_DIR", "CASE_full")
PROC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "processed"))
WIN, STEP = 60.0, 30.0
VIDEO = {1: "amusing1", 2: "amusing2", 3: "boring1", 4: "boring2", 5: "relaxed1", 6: "relaxed2", 7: "scary1", 8: "scary2",
         11: "blue"}
ACTIVE = {"amusing1", "amusing2", "scary1", "scary2"}


def _find(sub, kind):
    pats = [os.path.join(ROOT, "**", "interpolated", kind, f"sub_{sub}.csv"), os.path.join(ROOT, "**", kind, f"sub_{sub}.csv")]
    for p in pats:
        fs = glob.glob(p, recursive=True)
        if fs:
            return fs[0]
    return None


def emg_feats(x, prefix):
    x = np.asarray(x, float)
    x = x - np.nanmedian(x)
    return {f"{prefix}_rms": float(np.sqrt(np.nanmean(x ** 2))), f"{prefix}_mav": float(np.nanmean(np.abs(x))),
            f"{prefix}_p95": float(np.nanpercentile(np.abs(x), 95))}


def rsp_feats(x, fs):
    x = np.asarray(x, float)
    x = x - np.nanmean(x)
    f = {"rsp_std": float(np.nanstd(x)), "rsp_range": float(np.nanpercentile(x, 95) - np.nanpercentile(x, 5))}
    try:
        fr, p = sps.welch(np.nan_to_num(x), fs=fs, nperseg=min(len(x), int(30 * fs)))
        m = (fr >= 0.1) & (fr <= 0.7)
        f["rsp_rate"] = float(fr[m][np.argmax(p[m])] * 60.0)
        f["rsp_peak_power"] = float(np.log1p(p[m].max()))
    except Exception:
        f["rsp_rate"], f["rsp_peak_power"] = np.nan, np.nan
    return f


def one_subject(sub):
    fp, fa = _find(sub, "physiological"), _find(sub, "annotations")
    if fp is None or fa is None:
        return []
    ph = pd.read_csv(fp)
    an = pd.read_csv(fa)
    ph.columns = [c.strip().lower() for c in ph.columns]
    an.columns = [c.strip().lower() for c in an.columns]
    t = ph["daqtime"].to_numpy(float) / 1000.0
    vid = ph["video"].to_numpy()
    ta = an["jstime"].to_numpy(float) / 1000.0
    fs = 1000.0
    # R peaks once per recording on the 250-Hz ECG
    ecg = sps.decimate(np.nan_to_num(ph["ecg"].to_numpy(float)), 4)
    tp = t[0] + detect_rpeaks(ecg, 250.0)
    tb, rr = clean_rr(tp)
    rows = []
    run = np.concatenate([[0], np.cumsum(vid[1:] != vid[:-1])])
    count = {}
    for r in np.unique(run):
        idx = np.where(run == r)[0]
        v = int(vid[idx[0]])
        if v not in VIDEO:
            continue
        cond = VIDEO[v]
        count[cond] = count.get(cond, 0) + 1
        sess = f"S{sub}_{cond}" + (f"_{count[cond]}" if cond == "blue" else "")
        a, b = t[idx[0]], t[idx[-1]]
        ma = (ta >= a) & (ta <= b)
        if ma.sum() < 20 or b - a < 45:
            continue
        ar, va = an["arousal"].to_numpy(float)[ma], an["valence"].to_numpy(float)[ma]
        half = len(ar) // 2
        q = dict(q_arousal=float(np.mean(ar)), q_valence=float(np.mean(va)), q_arousal_h1=float(np.mean(ar[:half])),
                 q_arousal_h2=float(np.mean(ar[half:])), q_arousal_peak=float(np.percentile(ar, 90)))
        ws = a
        while ws + WIN <= b + 1e-6 or (ws == a and b - a >= 45):
            we = min(ws + WIN, b)
            i0, i1 = np.searchsorted(t, ws), np.searchsorted(t, we)
            seg = ph.iloc[i0:i1]
            f = {}
            m = (tb >= ws) & (tb < we)
            f.update(hrv_features(rr[m], tb[m], we - ws, prefix="ecg"))
            f.update(eda_features(seg["gsr"].to_numpy(float)[::100], 10.0, prefix="gsr"))
            f.update(basic_stats(seg["skt"].to_numpy(float)[::100], "skt"))
            f.update(basic_stats(seg["bvp"].to_numpy(float)[::10], "bvp"))
            f.update(rsp_feats(seg["rsp"].to_numpy(float)[::40], 25.0))
            for ch in ("emg_zygo", "emg_coru", "emg_trap"):
                f.update(emg_feats(seg[ch].to_numpy(float), ch))
            rows.append(dict(dataset="case", subject=f"S{sub}", session=sess, condition=cond, design=int(cond in ACTIVE),
                             win_start=ws - a, **q, **f))
            ws += STEP
            if we >= b:
                break
    return rows


def build(n_jobs=16, verbose=True):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(one_subject)(s) for s in range(1, 31))
    df = pd.DataFrame([r for rows in res for r in rows])
    os.makedirs(PROC, exist_ok=True)
    df.to_csv(os.path.join(PROC, "case_windows.csv"), index=False)
    if verbose:
        print("windows", df.shape, "sessions", df["session"].nunique(), "subjects", df["subject"].nunique())
        print(df.groupby("condition").agg(sessions=("session", "nunique"), windows=("session", "size"), arousal=("q_arousal", "mean"),
                                          valence=("q_valence", "mean")).to_string())
    return df


if __name__ == "__main__":
    build()
