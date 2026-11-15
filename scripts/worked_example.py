"""Worked example of Section 7.3: fit TRIAD once on all of MultiPhysio-HRC day 1 and print what a study would report."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from sklearn.linear_model import LogisticRegression

from triad.evaluation import load_dataset
from triad.model import TRIAD

d = load_dataset("mphrc")
q = d.Q_for(["q_stai"])
m = TRIAD(clf=LogisticRegression(C=0.1, max_iter=5000))
m.fit(d.X, d.cond, d.design, q, None, d.subj)
print("efficacy:", {c: round(v, 2) for c, v in sorted(m.pi_.items(), key=lambda kv: -kv[1])})
for name, lab in [("design", np.where(d.design >= 0, d.design, np.nan).astype(float)), ("STAI split", d.R["q_stai"])]:
    nz = m.label_noise(lab)
    print(f"{name}: eps={nz['eps']:.2f} e0={nz['e0']:.2f} e1={nz['e1']:.2f} kappa={nz['kappa']:.2f} ceiling={nz['ceiling']:.2f}")
print("sweeps accepted:", m.n_x_used_)
