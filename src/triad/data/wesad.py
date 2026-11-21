"""WESAD (Schmidt et al., ICMI 2018): 15 subjects; Base, TSST (stress), Fun (amusement), Medi 1, Medi 2.

Physiology: chest RespiBAN (ECG, EDA, EMG, RESP, TEMP, ACC). Window features are 37 descriptors
(X [n,37]) with protocol labels in {1 base, 2 TSST, 3 fun, 4 medi}. Each window is aligned to its
protocol session using the synchronized 700 Hz protocol stream. The questionnaire's
START and END use minutes.seconds on a different clock. The source feature archive
stores the midpoint of a 60-second window, not its start.

Self-reports (one per session, from SX_quest.csv):  STAI-6 (items 1,4,6 reversed; 6-24), PANAS negative affect
(10 standard NA items), PANAS 'stressed' item, PANAS positive affect, SAM valence and arousal (1-9).

Design: TSST = 1, Base / Medi 1 / Medi 2 / Fun = 0 (the standard WESAD stress vs. non-stress split); the condition
column keeps the five-level protocol so TRIAD can estimate one manipulation-efficacy value per session type.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from triad.data import raw_path

NPZ = os.environ.get("TRIAD_WESAD_NPZ") or os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "data", "processed", "wesad_chest.npz"))
RAW = raw_path("TRIAD_WESAD_DIR", "WESAD")
SESSIONS = ["Base", "TSST", "Medi 1", "Fun", "Medi 2"]
NA_IDX = [2, 5, 7, 8, 9, 12, 14, 16, 19, 20]  # 1-indexed PANAS negative-affect items
PA_IDX = [1, 3, 4, 6, 10, 11, 13, 15, 17, 18]
STRESSED_IDX = 21
Y2NAME = {1: "base", 2: "tsst", 3: "fun", 4: "medi"}


def questionnaire_seconds(value):
    minutes, sep, remainder = value.strip().partition(".")
    if not minutes.isdigit() or len(remainder)>2 or (sep and not remainder.isdigit()):
        raise ValueError(f"Invalid WESAD minutes.seconds clock: {value!r}")
    seconds = int(remainder.ljust(2,"0"))
    if seconds >= 60:
        raise ValueError(f"Invalid WESAD seconds field: {value!r}")
    return 60*int(minutes)+seconds


def questionnaire_order(lines):
    """Read the official named phases in the acquisition order of this participant."""
    for line in lines:
        if isinstance(line,bytes):
            line=line.decode("utf8")
        tag,*values=line.strip().split(";")
        if tag.strip().lstrip("#").strip().upper()=="ORDER":
            order=[s.strip() for s in values if s.strip() in SESSIONS]
            if len(order)==len(SESSIONS) and set(order)==set(SESSIONS):
                return order
    raise ValueError("Missing or incomplete named phase ORDER in WESAD questionnaire")


def parse_quest(path, legacy_decimal=False):
    with open(path, encoding="utf-8", errors="ignore") as stream:
        rows = [l.rstrip("\n").split(";") for l in stream]
    get = lambda key: [r for r in rows if r and r[0].strip().lstrip("#").strip().upper() == key]
    order = [x.strip() for x in get("ORDER")[0][1:] if x.strip()]
    clock = (lambda value: float(value)*60) if legacy_decimal else questionnaire_seconds
    start = [clock(x) for x in get("START")[0][1:] if x.strip()]
    end = [clock(x) for x in get("END")[0][1:] if x.strip()]
    panas = [[float(x) for x in r[1:] if x.strip()] for r in get("PANAS")]
    stai = [[float(x) for x in r[1:] if x.strip()] for r in get("STAI")]
    dim = [[float(x) for x in r[1:] if x.strip()] for r in get("DIM")]
    sess = {}
    qi = 0
    for k, name in enumerate(order):
        if name not in SESSIONS:
            continue
        p, s, d = panas[qi], stai[qi], dim[qi]
        qi += 1
        stai6 = sum(5 - v if i in (1, 4, 6) else v for i, v in enumerate(s, start=1))
        sess[name] = dict(start=start[k], end=end[k], q_stai6=stai6,
                          q_panas_na=sum(p[i - 1] for i in NA_IDX), q_panas_pa=sum(p[i - 1] for i in PA_IDX),
                          q_stressed=p[STRESSED_IDX - 1], q_valence=d[0], q_arousal=d[1])
    return sess


def synchronized_spans(labels, session_order):
    label = np.asarray(labels).ravel()
    edges = np.r_[0,np.flatnonzero(label[1:]!=label[:-1])+1,len(label)]
    spans = [(int(a),int(b),int(label[a])) for a,b in zip(edges[:-1],edges[1:])
             if label[a] in (1,2,3,4) and b-a >= 60*700]
    return named_spans(spans, session_order)


def named_spans(spans, session_order):
    chronological = sorted(spans,key=lambda row:row[0])
    names = list(session_order)
    codes = {"Base":1,"TSST":2,"Fun":3,"Medi 1":4,"Medi 2":4}
    if len(names)!=5 or set(names)!=set(codes):
        raise ValueError("Expected all five named questionnaire sessions in participant order")
    if [codes[name] for name in names] != [int(code) for _,_,code in chronological]:
        raise ValueError("Synchronized phase labels and participant questionnaire ORDER disagree")
    return {name:(int(a),int(b),int(code)) for name,(a,b,code) in zip(names,chronological)}


def build(out=None, verbose=True, clock="synchronized", source_npz=None, raw=None, spans=None):
    raw = Path(raw or RAW)
    if clock not in ("synchronized","legacy_decimal","questionnaire_only"):
        raise ValueError(f"Unknown clock convention {clock}")
    with np.load(source_npz or NPZ, allow_pickle=False) as z:
        X, y, t, subj, names = z["X"], z["y"], z["t"], z["subject"], list(z["names"])
        win = float(z["win"])
    rows = []
    for s in sorted(set(subj), key=lambda v: int(v[1:])):
        sess = parse_quest(raw / s / f"{s}_quest.csv", legacy_decimal=clock=="legacy_decimal")
        if clock=="synchronized":
            if spans is None:
                # Only load participant records from the authors' WESAD distribution.
                with open(raw / s / f"{s}.pkl","rb") as stream:
                    phase = synchronized_spans(pickle.load(stream,encoding="latin1")["label"],sess)
            else:
                phase = named_spans(spans[s],sess)
            if set(phase) != set(sess):
                raise ValueError(f"Session names differ between protocol and questionnaires for {s}")
        m = subj == s
        for xi, yi, ti in zip(X[m], y[m], t[m]):
            if clock=="synchronized":
                center = int(round(ti*700))
                hit = [n for n,(a,b,code) in phase.items() if a<=center<b and code==yi]
                if len(hit)!=1:
                    raise ValueError(f"Source center and label do not identify one session in {s}: {ti}, {yi}")
                name=hit[0]
                a,b,_=phase[name]
                half=int(round(win*700/2))
                overlap=max(0,min(center+half,b)-max(center-half,a))
                if overlap < .95*(2*half):
                    raise ValueError(f"Source window fails 95% original signal-label purity for {s}: {ti}")
                relative=(center-half-a)/700
            else:
                hit = [n for n, v in sess.items() if v["start"] - 1 <= ti < v["end"] + 1]
                if not hit:
                    continue
                name = hit[0]
                expect = {"Base": 1, "TSST": 2, "Fun": 3, "Medi 1": 4, "Medi 2": 4}[name]
                if expect != yi:
                    continue
                relative=ti-sess[name]["start"]
            v = sess[name]
            r = {"dataset": "wesad", "subject": s, "session": f"{s}_{name.replace(' ', '')}",
                 "condition": name.replace(" ", "").lower(), "design": 1 if name == "TSST" else 0, "win_start": relative}
            r.update({k: v[k] for k in v if k.startswith("q_")})
            r.update(dict(zip(names, xi.astype(float))))
            rows.append(r)
        if verbose:
            print(s, {k: (round(v["q_stai6"], 1), v["q_arousal"]) for k, v in sess.items()})
    df = pd.DataFrame(rows)
    if out:
        Path(out).parent.mkdir(parents=True,exist_ok=True)
        # Both distributed tables have this byte representation and are checked by SHA-256.
        df.to_csv(out, index=False, lineterminator="\r\n")
        if verbose:
            print("saved", out, df.shape)
    return df


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clock",choices=("synchronized","legacy_decimal","questionnaire_only"),default="synchronized")
    parser.add_argument("--source-npz",type=Path)
    parser.add_argument("--raw",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    stem={"synchronized":"wesad_clock_corrected","legacy_decimal":"wesad_windows_legacy",
          "questionnaire_only":"wesad_questionnaire_only"}[args.clock]
    destination=args.out or Path(__file__).resolve().parents[3]/"data"/"processed"/(stem+".csv")
    build(destination,clock=args.clock,source_npz=args.source_npz,raw=args.raw)
