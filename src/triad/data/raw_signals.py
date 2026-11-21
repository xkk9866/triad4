"""Raw physiological signals for the temporal (end-to-end) detectors.

Each builder writes one compressed archive  data/processed/<corpus>_raw.npz  holding, for every session of the
window-level table, the multichannel signal resampled to a common rate:

    x        float32 [sum_T, C]   all sessions concatenated in time
    start    int64   [n_sess]     offset of each session in x
    length   int64   [n_sess]     number of samples of each session
    session  str     [n_sess]     session id, identical to the `session` column of <corpus>_windows.csv
    subject  str     [n_sess]
    channels str     [C]
    fs       float                sampling rate after resampling (Hz)

The session ids are those of the feature tables, so labels, questionnaires and conditions are joined from there and
the raw-signal detectors see exactly the sessions the feature-based detectors see.

    python -m triad.data.raw_signals mphrc      (needs TRIAD_MPHRC_ZIP or TRIAD_MPHRC_RAW_DIR)
    python -m triad.data.raw_signals wesad      (needs TRIAD_WESAD_DIR)
    python -m triad.data.raw_signals sensecobot (needs TRIAD_SENSECOBOT_DIR)
"""
from __future__ import annotations

import io
import os
import pickle
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from triad.data import raw_path

PROC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "processed"))
FS = 64.0


def _save(name, sig, sess, subj, channels, out=None):
    order = np.argsort(np.array(sess))
    sig, sess, subj = [sig[k] for k in order], [sess[k] for k in order], [subj[k] for k in order]
    length = np.array([len(s) for s in sig], dtype=np.int64)
    start = np.concatenate([[0], np.cumsum(length)[:-1]]).astype(np.int64)
    x = np.concatenate(sig, 0).astype(np.float32)
    out = out or os.path.join(PROC, f"{name}_raw.npz")
    np.savez_compressed(out, x=x, start=start, length=length, session=np.array(sess), subject=np.array(subj),
                        channels=np.array(channels), fs=FS)
    print("saved", out, x.shape, "sessions", len(sess), "minutes", round(x.shape[0] / FS / 60, 1))


def _clean(v):
    v = np.asarray(v, dtype=np.float64)
    bad = ~np.isfinite(v)
    if bad.all():
        return np.zeros_like(v)
    if bad.any():
        idx = np.arange(len(v))
        v = np.interp(idx, idx[~bad], v[~bad])
    return v


# ----------------------------------------------------------------------------- MultiPhysio-HRC (256 Hz, filtered)
def _mphrc_one(args):
    src, name = args
    from triad.data.mphrc import map_rep, norm_class
    if src.lower().endswith(".zip"):
        with zipfile.ZipFile(src) as z:
            raw = z.read(name)
        df = pd.read_csv(io.BytesIO(raw), usecols=["ID", "Class", "Repetition", "ECG", "EDA", "EMG", "RESP"])
    else:
        df = pd.read_csv(os.path.join(src, name), usecols=["ID", "Class", "Repetition", "ECG", "EDA", "EMG", "RESP"])
    if len(df) < 256 * 20:
        return None
    import re
    cls, rep0 = norm_class(df["Class"].iloc[0]), int(df["Repetition"].iloc[0])
    m = re.match(r"^(manual-task|cobot-task|rest)-(\d+)$", cls)  # day-2 files carry the repetition in the class name
    if m:
        cls, rep0 = m.group(1), int(m.group(2))
    rep = map_rep(cls, rep0)
    if rep <= 0:
        return None
    sid = f"S{int(df['ID'].iloc[0])}"
    x = np.stack([resample_poly(_clean(df[c].to_numpy()), 1, 4) for c in ["ECG", "EDA", "EMG", "RESP"]], 1)
    return f"{sid}_{cls}_r{rep}", sid, x.astype(np.float32), len(df)


def build_mphrc(n_jobs=12):
    from joblib import Parallel, delayed
    src = os.environ.get("TRIAD_MPHRC_ZIP") or os.environ.get("TRIAD_MPHRC_RAW_DIR") or raw_path("TRIAD_MPHRC_ZIP", "MultiPhysio-HRC", "physiological_data.zip")
    if src.lower().endswith(".zip"):
        with zipfile.ZipFile(src) as z:
            names = [n for n in z.namelist() if "/filtered/" in n.replace("\\", "/") and n.lower().endswith(".csv")]
    else:
        names = [os.path.relpath(os.path.join(r, f), src) for r, _, fs in os.walk(src) for f in fs if f.lower().endswith(".csv")]
    print("files", len(names), flush=True)
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_mphrc_one)((src, n)) for n in names)
    res = [r for r in res if r is not None]
    keep = set(pd.read_csv(os.path.join(PROC, "mphrc_windows.csv"), usecols=["session"])["session"])
    res = [r for r in res if r[0] in keep]
    print("sessions matched to the feature table:", len(res), "of", len(keep))
    _save("mphrc", [r[2] for r in res], [r[0] for r in res], [r[1] for r in res], ["ECG", "EDA", "EMG", "RESP"])


# ----------------------------------------------------------------------------- WESAD (chest RespiBAN, 700 Hz)
def build_wesad(legacy_order=False, out=None):
    from triad.data.wesad import questionnaire_order, synchronized_spans

    root = raw_path("TRIAD_WESAD_DIR", "WESAD")
    sig, sess, subj = [], [], []
    for s in sorted([d for d in os.listdir(root) if d.startswith("S") and os.path.isdir(os.path.join(root, d))], key=lambda v: int(v[1:])):
        with open(os.path.join(root, s, f"{s}.pkl"), "rb") as f:
            d = pickle.load(f, encoding="latin1")
        ch = d["signal"]["chest"]
        lab = np.asarray(d["label"]).ravel()
        X = np.concatenate([np.asarray(ch[k], dtype=np.float64).reshape(len(lab), -1) for k in ["ECG", "EDA", "EMG", "Resp", "Temp", "ACC"]], 1)
        with open(os.path.join(root, s, f"{s}_quest.csv"), "rb") as stream:
            order=questionnaire_order(stream)
        if legacy_order:
            med=iter(("Medi 1","Medi 2"))
            order=[next(med) if name.startswith("Medi") else name for name in order]
        for name,(start,end,_) in synchronized_spans(lab,order).items():
            seg = X[start:end]
            x = np.stack([resample_poly(_clean(seg[:, c]), 16, 175) for c in range(seg.shape[1])], 1)
            sig.append(x.astype(np.float32)); sess.append(f"{s}_{name.replace(' ','')}"); subj.append(s)
        print(s, [(a, round(len(b) / FS / 60, 1)) for a, b in zip(sess[-5:], sig[-5:])], flush=True)
    _save("wesad", sig, sess, subj, ["ECG", "EDA", "EMG", "RESP", "TEMP", "ACCx", "ACCy", "ACCz"], out)


# ----------------------------------------------------------------------------- SenseCobot (Shimmer ECG/GSR + E4)
def build_sensecobot():
    from triad.data.sensecobot import TASKS, _anchor, _find, _load
    import glob
    import re
    root = raw_path("TRIAD_SENSECOBOT_DIR", "SenseCobot")
    pids = sorted({re.search(r"P_(\d+)\.csv", f).group(1) for f in glob.glob(os.path.join(root, "EDA_Empatica_Signals", "*.csv"))})
    sig, sess, subj = [], [], []
    for pid in pids:
        for task in TASKS:
            ecg = _load(_find(root, "ECG_Shimmer3_Signals", "ECG", task, pid), ["ECG LL-RA CAL"])
            gsr = _load(_find(root, "GSR_Shimmer3_Signals", "GSR", task, pid), ["GSR Conductance CAL"])
            e4 = _load(_find(root, "EDA_Empatica_Signals", "EDA_Empatica", task, pid), ["EDA", "HR", "TEMP", "ACC_X", "ACC_Y", "ACC_Z"])
            _anchor([ecg, gsr, e4])
            avail = [d for d in (ecg, gsr, e4) if d is not None and len(d) > 10 and np.isfinite(d["t"].iloc[0])]
            if not avail:
                continue
            kinds = {d.attrs.get("time_kind") for d in avail}
            if len(kinds) > 1:
                ecg, gsr, e4 = [d if (d is not None and d.attrs.get("time_kind") == "absolute") else None for d in (ecg, gsr, e4)]
                avail = [d for d in (ecg, gsr, e4) if d is not None]
            t0 = min(d["t"].iloc[0] for d in avail)
            t1 = max(d["t"].iloc[-1] for d in avail)
            if t1 - t0 < 30:
                continue
            tt = np.arange(t0, t1, 1.0 / FS)

            def on_grid(df, col):
                if df is None or col not in df.columns:
                    return np.zeros(len(tt)), 0.0
                t, v = df["t"].to_numpy(), pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
                ok = np.isfinite(t) & np.isfinite(v)
                if ok.sum() < 10:
                    return np.zeros(len(tt)), 0.0
                t, v = t[ok], v[ok]
                o = np.argsort(t)
                y = np.interp(tt, t[o], v[o])
                inside = (tt >= t[o][0]) & (tt <= t[o][-1])
                return np.where(inside, y, np.nan), float(inside.mean())

            cols = [(ecg, "ECG LL-RA CAL"), (gsr, "GSR Conductance CAL"), (e4, "EDA"), (e4, "HR"), (e4, "TEMP")]
            chans = [on_grid(df, c)[0] for df, c in cols]
            if e4 is not None and all(c in e4.columns for c in ("ACC_X", "ACC_Y", "ACC_Z")):
                acc = np.sqrt(sum(pd.to_numeric(e4[c], errors="coerce").to_numpy(dtype=float) ** 2 for c in ("ACC_X", "ACC_Y", "ACC_Z")))
                tmp = e4.copy(); tmp["ACCM"] = acc
                chans.append(on_grid(tmp, "ACCM")[0])
            else:
                chans.append(np.zeros(len(tt)))
            x = np.stack(chans, 1)
            sig.append(x.astype(np.float32)); sess.append(f"P{pid}_{task.replace(' ', '')}"); subj.append(f"P{pid}")
        print("P" + pid, len(sig), flush=True)
    _save("sensecobot", sig, sess, subj, ["ECG", "GSR", "E4_EDA", "E4_HR", "E4_TEMP", "E4_ACC"])


if __name__ == "__main__":
    which = sys.argv[1]
    if which=="wesad":
        import argparse
        parser=argparse.ArgumentParser(description="Build synchronized WESAD raw waveforms")
        parser.add_argument("--legacy-order",action="store_true",help="Name meditations by occurrence for historical replay")
        parser.add_argument("--out",help="Optional separate output archive")
        args=parser.parse_args(sys.argv[2:])
        build_wesad(legacy_order=args.legacy_order,out=args.out)
    else:
        {"mphrc": build_mphrc, "sensecobot": build_sensecobot}[which]()
