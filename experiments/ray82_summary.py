"""Paired, family-stratified bootstrap, conditional on the three fixed seeds."""
from hashlib import sha256
import json

import numpy as np
from brizolite.transfer66 import HELD
from experiments.ray82_eval import CKPT, ROOT, ARMS, SKILLS

FAMILIES = dict(transfer=3,reword=5,negation=3,quartets=3,lamps=5,compound=5,domains=4,
                tables=4,objects=4,language=4,new_rules=4)


def resample(values,rng):
    # Rows are contiguous within a family. Each column holds one source cluster.
    families,n = values.shape
    samples = np.zeros(5000)
    for group in values:
        for i in range(0,len(samples),100):
            samples[i:i+100] += group[rng.integers(n,size=(100,n))].mean(1)/families
    return samples


def compare(first,second):
    rng = np.random.default_rng(82)
    def interval(point,samples):
        return [float(point),*np.quantile(samples,[.025,.975]).tolist()]
    output = {}
    macro = []
    for key in first:
        panel = key.removesuffix("_both").removesuffix("_flip")
        diff = (first[key]-second[key]).mean(0)
        samples = resample(diff.reshape(FAMILIES.get(panel,1),-1),rng)
        output[key] = interval(diff.mean(),samples)
        if key in SKILLS:
            macro.append(samples)
    output["macro"] = interval(np.mean([output[k][0] for k in SKILLS]),np.mean(macro,0))
    return output


def average(rows):
    if isinstance(rows[0],dict):
        return {key:average([r[key] for r in rows]) for key in rows[0]}
    return float(np.mean(rows))


def main():
    raw = {}
    report = dict(means={},paired={},sha256={})
    for arm in ("v81",*ARMS):
        rows = json.loads((ROOT/f"{arm}.json").read_text())
        stats = json.loads((CKPT/f"{arm}.json").read_text())
        raw[arm] = {k:np.array([r[k] for r in rows],float) for k in rows[0]}
        means = average(list(stats["seeds"].values()))
        assert all(np.isclose(v.mean(),means[k]) for k,v in raw[arm].items())
        means["by_rule"] = dict(zip(HELD,raw[arm]["new_rules"].reshape(3,4,160).mean((0,2)).tolist(),strict=True))
        report["means"][arm] = means
    for a,b in (("prism","v81"),("control","v81"),("prism","control")):
        report["paired"][a+"_minus_"+b] = compare(raw[a],raw[b])
    for path in sorted(CKPT.glob("*.safetensors")):
        report["sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
    (CKPT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
