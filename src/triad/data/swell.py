"""SWELL-KW (Koldijk et al., ICMI 2014; DANS doi:10.17026/dans-x55-69zp, CC BY-NC-SA 4.0).

25 participants did knowledge work in three blocks: neutral (N), email interruptions (I) and time pressure (T),
each followed by a questionnaire (stress, mental effort, SAM arousal, NASA-TLX); a short relax period (R) precedes
the blocks.  Physiology: per-minute heart rate, RMSSD and skin-conductance level from the released feature table
"D - Physiology features (HR_HRV_SCL - final).csv" (999 = missing).  Design: N = 0, I = 1, T = 1.  Relax minutes
carry no report and serve only the per-participant normalisation.

Run:  python -m triad.data.swell <dir with f_189473 (physiology) and f_170775 (questionnaire)>
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def build(raw):
    p = pd.read_csv(os.path.join(raw, "f_189473"))
    p = p[p["PP"].notna()][["PP", "C", "Condition", "timestamp", "HR", "RMSSD", "SCL"]].copy()
    for c in ("HR", "RMSSD", "SCL"):
        p[c] = pd.to_numeric(p[c], errors="coerce").replace(999, np.nan)
    q = pd.read_csv(os.path.join(raw, "f_170775"), sep="\t")
    q = q[q["PP"].notna() & q["Blok"].notna() & ~q["PP"].isin(["SP", "MP"])].copy()   # SP, MP: pilots
    q["subject"] = "PP" + q["PP"].astype(str)
    q["C"] = q["Blok"].astype(int)
    q = q.rename(columns={"Stress": "q_stress", "MentalEffort": "q_effort", "Arousal(recoded)": "q_arousal"})
    p["subject"] = p["PP"]
    p["C"] = p["C"].astype(int)
    df = p.merge(q[["subject", "C", "q_stress", "q_effort", "q_arousal"]], on=["subject", "C"], how="left")
    rel = df["Condition"] == "R"
    df.loc[rel, ["q_stress", "q_effort", "q_arousal"]] = np.nan
    df["condition"] = df["Condition"].map({"N": "neutral", "I": "interruption", "T": "timepressure", "R": "rest"})
    df["design"] = df["Condition"].map({"N": 0, "I": 1, "T": 1, "R": 0})
    df["session"] = df["subject"] + "_c" + df["C"].astype(str) + "_" + df["condition"]
    df["win_start"] = df.groupby("session").cumcount() * 60.0
    df["dataset"] = "swell"
    out = df[["dataset", "subject", "session", "condition", "design", "win_start", "q_stress", "q_effort", "q_arousal",
              "HR", "RMSSD", "SCL"]].rename(columns={"HR": "hr_mean", "RMSSD": "hrv_rmssd", "SCL": "eda_scl"})
    return out


if __name__ == "__main__":
    out = build(sys.argv[1])
    path = os.path.join(ROOT, "data", "processed", "swell_windows.csv")
    out.to_csv(path, index=False)
    print(path, out.shape, out.groupby("condition").size().to_dict())
