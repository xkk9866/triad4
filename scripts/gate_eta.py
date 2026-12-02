"""Learned within-condition gain eta and efficacy spread tau of GATE per setting (primary instrument, mean over the
leave-one-participant-out folds).  Training is deterministic, so this refits exactly the stored models.
Writes results/gate/eta.json."""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from gate.core import make_folds, train  # noqa: E402
from gate.methods import build  # noqa: E402
from gate_real import ALL, INSTR, get_data  # noqa: E402

out = {}
for ds in ALL:
    d = get_data(ds)
    q = INSTR[ds][0]
    D, _ = make_folds(d.X, d.cond, d.design, d.R[q], d.Q[:, d.qnames.index(q)], d.subj)
    m = build("GATE")
    s, p = train(m, D)
    stored = np.load(os.path.join(ROOT, "results", "gate", "real", ds, q, "GATE.npy"))
    out[ds] = {"eta": float(m.eta(p).mean()), "tau": float(torch.exp(p["ltau"][:, 0]).mean()),
               "beta": float(torch.nn.functional.softplus(p["lbeta"]).mean()), "same": bool(np.allclose(s, stored, atol=1e-4))}
    print(ds, out[ds], flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "gate", "eta.json"), "w"), indent=1)
