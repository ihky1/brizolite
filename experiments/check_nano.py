"""Integration checks with real weights. Run as python -m experiments.check_nano."""
from pathlib import Path
import json
import sys
import torch
from safetensors.torch import load_file
from brizolite.data import questions
from brizolite.metrics import check
from brizolite.nano import BASE, Nano
from brizolite.train import load, prepare, report, run

torch.set_num_threads(4)
root = Path("checkpoints/nano-v1")
model = Nano(sys.argv[1] if len(sys.argv)>1 else BASE)
model.reader.load_state_dict(load_file(root / "reader.safetensors"))
model.eval()


def compare(a,b):
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].keys() == b[k].keys()
        assert max(abs(p-b[k][label]) for label,p in a[k].items()) < 1e-5


state = "Please refund me today."
qs = questions()
reference = model.predict(state, qs)
for k,q in qs.items():
    check(reference[k],q)
    swapped = dict(q,criteria=dict(reversed(q["criteria"].items())))
    compare({k:reference[k]},model.predict(state,{k:swapped}))
with torch.no_grad():
    features = prepare(model,load("dev"))
    result = report(model.reader, features)
    saved = json.loads((root / "dev.json").read_text())
    assert abs(result["macro"]["nll"] - saved["macro"]["nll"]) < 1e-5
    probes = features[::50]
    cached = run(model.reader,probes)
    for r, *_ in probes:
        compare(cached[r["id"]], model.predict(r["state"],r["questions"]))
print("Passed reload, distributions, permutation, isolation and cached feature parity.")
