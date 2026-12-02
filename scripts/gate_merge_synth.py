"""Merge benchmark results written by parallel processes into results/gate/synth_<data>.json and check that every one
of the 36 studies has every required method.

    python scripts/gate_merge_synth.py            # Fashion-MNIST (all methods and ablations)
    python scripts/gate_merge_synth.py cifar      # CIFAR-10 (methods only)
"""
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results", "gate")
BASE = ["Oracle", "Cond", "Report", "CoNAL", "WeaSEL", "SOP", "GeoCrowdNet", "MaDL", "CCC", "Annot-Mix", "GroupDRO",
        "GATE", "GeoCrowdNet-C", "CoNAL-C", "CCC-C"]
ABL = ["GATE-both", "GATE-noev", "GATE-insgate", "GATE-flat", "GATE-nonorm", "GATE-fixed", "GATE-noanchor",
       "GATE-nogate", "GATE-binary", "GATE-allpriors"]

data = sys.argv[1] if len(sys.argv) > 1 else "fmnist"
methods = BASE + (ABL if data == "fmnist" else [])
path = os.path.join(RES, f"synth_{data}.json")
main = json.load(open(path)) if os.path.exists(path) else {}
for f in sorted(glob.glob(os.path.join(RES, "shards", f"synth_{data}_*.json"))):
    for k, v in json.load(open(f)).items():
        main.setdefault(k, {}).update(v)
missing = [(k, m) for k in main for m in methods if m not in main[k]]
print(len(main), "studies;", len(missing), "missing entries", missing[:10])
if len(main) != 36 or missing:
    sys.exit(1)
json.dump(main, open(path, "w"), indent=1)
print("merged into", path)
