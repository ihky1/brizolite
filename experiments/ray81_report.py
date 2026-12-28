"""Aggregate the three matched seeds. Keep per-family breakdowns and input provenance."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from brizolite.transfer66 import HELD, examples

RUN = Path("runs/ray81")
CKPT = Path("checkpoints/ray-v8.1")


def aggregate(rows):
    if isinstance(rows[0],dict):
        return {k:aggregate([r[k] for r in rows]) for k in rows[0]}
    return mean(rows)


def main():
    report = {}
    tasks = list(examples(True))
    labels = np.array([row["domain"] for row in tasks])
    for name in ("v8","v81"):
        data = json.loads((CKPT/f"{name}.json").read_text())
        previous = json.loads((CKPT/f"retention-{name}.json").read_text())
        raw = json.loads((RUN/f"{name}.json").read_text())
        assert list(data["seeds"])==list(previous["seeds"])==["17","29","43"]
        values = aggregate(list(data["seeds"].values()))
        correct = np.asarray(raw["new_rules"])
        assert correct.shape==(3,len(tasks))
        values["by_rule"] = {key:float(correct[:,labels==key].mean()) for key in HELD}
        assert np.isclose(mean(values["by_rule"].values()),values["new_rules"]["accuracy"])
        values["older_panels"] = aggregate(list(previous["seeds"].values()))
        report[name] = values
    weights = {p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(CKPT.glob("*.safetensors"))}
    assert len(weights)==3
    report["weights_sha256"] = weights
    (CKPT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
