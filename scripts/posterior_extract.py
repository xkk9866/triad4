"""Session-level posterior and 2-D embedding on the MultiPhysio-HRC full protocol."""
import json
import os
import sys

import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from triad.evaluation import load_dataset, make_method  # noqa: E402

out = {}
for name in ["mphrc_all", "sensecobot"]:
    data = load_dataset(name)
    q = "q_stai" if name == "mphrc_all" else "q_nasaAB"
    j = data.qnames.index(q)
    m = make_method("triad", "lr")
    m.fit(data.X, data.cond, data.design, data.Q[:, [j]], R=data.R[q], subj=data.subj)
    X = StandardScaler().fit_transform(np.nan_to_num(data.X))
    Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X)
    out[name] = dict(gamma=np.asarray(m.gamma_).round(4).tolist(), cond=[str(c) for c in data.cond],
                     design=[int(d) for d in data.design], q=[None if not np.isfinite(v) else float(v) for v in data.Q[:, j]],
                     R=[None if np.isnan(r) else int(r) for r in data.R[q]], z=Z.round(3).tolist(),
                     pi={k: float(v) for k, v in m.pi_.items()})
    print(name, len(Z))
json.dump(out, open(os.path.join(ROOT, "results", "posterior.json"), "w"))
