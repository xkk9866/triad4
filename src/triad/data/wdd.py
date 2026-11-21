"""Wearable Device Dataset from Induced Stress and Structured Exercise Sessions (Hongn et al., PhysioNet, v1.0.1).

36 participants wore an Empatica E4 during a stress-induction protocol and rated their stress (0-10) after every
stage; most of them also completed an aerobic and an anaerobic cycling session with the same wristband.

Stress protocol, first version (S01-S18, 13 button presses t1..t13):
    baseline [t1,t2]  Stroop [t3,t4]  first rest [t4,t5]  TMCT [t5,t6]  second rest [t6,t7]
    real opinion [t7,t8]  opposite opinion [t9,t10]  subtraction [t11,t12]
second version (f01-f18, 9 presses; no Stroop, 10-minute rests with a relaxing video):
    baseline [t1-180 s,t1]  TMCT [t2,t3]  first rest [t3,t4]  real opinion [t4,t5]  opposite opinion [t6,t7]
    second rest [t7,t8]  subtraction [t8,t9]
The opinion and subtraction stages last about 30 s, so this corpus is analysed in 30-second windows.

Design intent: baseline and the two rests = 0; Stroop, TMCT, the two opinion tasks and the subtraction = 1.
Outputs (data/processed): wdd_windows.csv (stress protocol, unified schema), wdd_exercise_windows.csv (cycling
sessions, same features, no reports) and wdd_raw.npz (BVP, EDA, TEMP, ACC at 64 Hz per stage).

    TRIAD_WDD_DIR=/path/to/Wearable_Dataset-root python -m triad.data.wdd
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from triad.data import raw_path
from triad.features import acc_features, basic_stats, eda_features, hrv_features

ROOT = raw_path("TRIAD_WDD_DIR", "wearable-device-dataset")
PROC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "processed"))
WIN = 30.0
CALM = {"baseline", "rest1", "rest2"}
V1 = [("baseline", 1, 2), ("stroop", 3, 4), ("rest1", 4, 5), ("tmct", 5, 6), ("rest2", 6, 7), ("real", 7, 8),
      ("opposite", 9, 10), ("subtract", 11, 12)]
V2 = [("tmct", 2, 3), ("rest1", 3, 4), ("real", 4, 5), ("opposite", 6, 7), ("rest2", 7, 8), ("subtract", 8, 9)]
QCOL = {"Baseline": "baseline", "Stroop": "stroop", "First Rest": "rest1", "TMCT": "tmct", "Second Rest": "rest2",
        "Real Opinion": "real", "Opposite Opinion": "opposite", "Subtract": "subtract"}
# rows at which the duplicated second copy of S02's stress recording starts (data_constraints.txt)
S02_CUT = {"ACC": 49545, "BVP": 99091, "EDA": 6195, "TEMP": 6195}


def _t(s):
    return pd.Timestamp(str(s).strip()).timestamp()


def read_e4(folder, cut=None):
    """dict signal -> (t0 [s, epoch], fs, values); plus 'IBI' -> (t0, times, intervals) and 'tags' -> epoch seconds."""
    out = {}
    for name in ["EDA", "BVP", "TEMP", "HR", "ACC"]:
        p = os.path.join(folder, f"{name}.csv")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            head = f.readline().strip().split(",")[0]
            fs = float(f.readline().strip().split(",")[0])
        v = np.loadtxt(p, delimiter=",", skiprows=2, ndmin=2)
        if cut and name in cut:
            v = v[: cut[name] - 2]
        out[name] = (_t(head), fs, v if name == "ACC" else v[:, 0])
    p = os.path.join(folder, "IBI.csv")
    if os.path.exists(p) and os.path.getsize(p) > 30:
        with open(p) as f:
            head = f.readline().strip().split(",")[0]
        try:
            v = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
            out["IBI"] = (_t(head), v[:, 0], v[:, 1])
        except Exception:
            pass
    p = os.path.join(folder, "tags.csv")
    tags = []
    if os.path.exists(p) and os.path.getsize(p) > 0:
        tags = [_t(l) for l in open(p).read().splitlines() if l.strip()]
    out["tags"] = np.array(tags)
    return out


def _seg(sig, a, b):
    t0, fs, v = sig
    i, j = int(round((a - t0) * fs)), int(round((b - t0) * fs))
    return v[max(i, 0):max(j, 0)], fs


def window_features(e4, a, b, valid_ppg=True):
    f = {}
    x, fs = _seg(e4["EDA"], a, b)
    f.update(eda_features(x, fs, prefix="eda"))
    acc, _ = _seg(e4["ACC"], a, b)
    f.update(acc_features(acc / 64.0, "acc"))
    if valid_ppg:
        hr, _ = _seg(e4["HR"], a, b) if "HR" in e4 else (np.array([]), 1.0)
        f.update(basic_stats(hr, "hr"))
        tp, _ = _seg(e4["TEMP"], a, b)
        f.update(basic_stats(tp, "temp"))
        bvp, _ = _seg(e4["BVP"], a, b)
        f["bvp_std"] = float(np.std(bvp)) if len(bvp) else np.nan
        f["bvp_range"] = float(np.percentile(bvp, 95) - np.percentile(bvp, 5)) if len(bvp) else np.nan
        if "IBI" in e4:
            t0, tt, rr = e4["IBI"]
            m = (t0 + tt >= a) & (t0 + tt < b)
            f.update(hrv_features(rr[m], tt[m], b - a, prefix="ibi"))
    return f


def windows(a, b, win=WIN):
    if b - a < win:
        return [(a, a + win)] if b - a >= 15 else []
    return [(a + k * win, a + (k + 1) * win) for k in range(int((b - a) // win))]


def raw_segment(e4, a, b, fs_out=64):
    ch = []
    for name, up in [("BVP", 1), ("EDA", 16), ("TEMP", 16)]:
        v, _ = _seg(e4[name], a, b)
        v = np.asarray(v, float)
        ch.append(resample_poly(v, up, 1) if up > 1 and len(v) > 4 else v)
    acc, _ = _seg(e4["ACC"], a, b)
    for k in range(3):
        v = acc[:, k].astype(float) / 64.0
        ch.append(resample_poly(v, 2, 1) if len(v) > 4 else v)
    n = min(len(c) for c in ch)
    return np.stack([c[:n] for c in ch], 1).astype(np.float32) if n > 0 else None


def stress_stages(sid, folder_root):
    """[(condition, start, end, e4)] of one participant's stress session."""
    if sid == "f14":
        ea, eb = read_e4(os.path.join(folder_root, "f14_a")), read_e4(os.path.join(folder_root, "f14_b"))
        t0, fs, v = ea["EDA"]
        end_a = t0 + len(v) / fs
        st = [("baseline", max(t0, end_a - 180.0), end_a, ea)]
        tg = eb["tags"]
        return st + [(c, tg[i - 1], tg[j - 1], eb) for c, i, j in V2 if len(tg) >= j]
    e4 = read_e4(os.path.join(folder_root, sid), cut=S02_CUT if sid == "S02" else None)
    tg = e4["tags"]
    if sid.startswith("S"):
        return [(c, tg[i - 1], tg[j - 1], e4) for c, i, j in V1 if len(tg) >= j]
    t0 = e4["EDA"][0]
    st = [("baseline", max(t0, tg[0] - 180.0), tg[0], e4)]
    return st + [(c, tg[i - 1], tg[j - 1], e4) for c, i, j in V2 if len(tg) >= j]


def build(verbose=True):
    lab = pd.concat([pd.read_csv(os.path.join(ROOT, f), index_col=0) for f in ("Stress_Level_v1.csv", "Stress_Level_v2.csv")])
    sroot = os.path.join(ROOT, "Wearable_Dataset", "STRESS")
    subjects = sorted({d.split("_")[0] for d in os.listdir(sroot)})
    rows, raw, raw_sess, raw_subj = [], [], [], []
    for sid in subjects:
        for cond, a, b, e4 in stress_stages(sid, sroot):
            t0, fs, v = e4["EDA"]
            b = min(b, t0 + len(v) / fs)
            q = lab.loc[sid].get({v_: k for k, v_ in QCOL.items()}[cond], np.nan) if sid in lab.index else np.nan
            sess = f"{sid}_{cond}"
            ws = windows(a, b)
            for wa, wb in ws:
                f = window_features(e4, wa, wb, valid_ppg=(sid != "f07"))
                rows.append(dict(dataset="wdd", subject=sid, session=sess, condition=cond, design=int(cond not in CALM),
                                 win_start=wa - a, q_stress=float(q), **f))
            if ws:
                seg = raw_segment(e4, ws[0][0], ws[-1][1])
                if seg is not None:
                    if sid == "f07":
                        seg[:, [0, 2]] = 0.0
                    raw.append(seg); raw_sess.append(sess); raw_subj.append(sid)
    df = pd.DataFrame(rows)
    os.makedirs(PROC, exist_ok=True)
    df.to_csv(os.path.join(PROC, "wdd_windows.csv"), index=False)
    if verbose:
        print("stress windows", df.shape, "sessions", df["session"].nunique(), "subjects", df["subject"].nunique())
        print(df.groupby("condition").agg(sessions=("session", "nunique"), windows=("session", "size"), q=("q_stress", "mean")))
    order = np.argsort(np.array(raw_sess))
    length = np.array([len(raw[k]) for k in order], dtype=np.int64)
    np.savez_compressed(os.path.join(PROC, "wdd_raw.npz"), x=np.concatenate([raw[k] for k in order], 0),
                        start=np.concatenate([[0], np.cumsum(length)[:-1]]).astype(np.int64), length=length,
                        session=np.array(raw_sess)[order], subject=np.array(raw_subj)[order],
                        channels=np.array(["BVP", "EDA", "TEMP", "ACCx", "ACCy", "ACCz"]), fs=64.0)
    # ---- exercise sessions: every 30-s window between the first and the last button press
    rows = []
    for kind in ["AEROBIC", "ANAEROBIC"]:
        eroot = os.path.join(ROOT, "Wearable_Dataset", kind)
        for d in sorted(os.listdir(eroot)):
            sid = d.split("_")[0]
            e4 = read_e4(os.path.join(eroot, d))
            if "EDA" not in e4:
                continue
            t0, fs, v = e4["EDA"]
            tg = e4["tags"]
            a = tg[0] if len(tg) else t0
            b = min(tg[-1] if len(tg) > 1 else t0 + len(v) / fs, t0 + len(v) / fs)
            for wa, wb in windows(a, b):
                seg_i = int(np.searchsorted(tg, wa, side="right")) if len(tg) else 0
                f = window_features(e4, wa, wb, valid_ppg=not (kind == "ANAEROBIC" and sid == "S01" and False))
                rows.append(dict(dataset="wdd_ex", subject=sid, session=f"{d}_{kind.lower()}", condition=kind.lower(),
                                 design=-1, win_start=wa - a, segment=seg_i, **f))
    ex = pd.DataFrame(rows)
    ex.to_csv(os.path.join(PROC, "wdd_exercise_windows.csv"), index=False)
    if verbose:
        print("exercise windows", ex.shape, ex.groupby("condition")["subject"].nunique().to_dict())
    return df, ex


if __name__ == "__main__":
    build()
