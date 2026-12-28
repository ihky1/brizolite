"""Cache Prism's first-step predictions, without test feedback to Ray."""
import json
from time import perf_counter
import torch

from experiments.prism08_data import ROOT as SCONE,volumes
from experiments.prism09_demo import Path
from experiments.prism10_demo import Search
from experiments.ray91_data import ROOT


def main():
    torch.set_num_threads(4)
    model = Search()
    scenes = json.loads((SCONE/"test.json").read_text())
    rows = []
    start = perf_counter()
    for i in range(0,len(scenes),32):
        chunk = scenes[i:i+32]
        states = [volumes(s["initial_env"]) for s in chunk]
        cmds = [s["utterances"][0] for s in chunk]
        out = model.batch([[Path(s)] for s in states],[u["instruction"] for u in cmds])
        for before,u,(paths,*_) in zip(states,cmds,out,strict=True):
            rows.append([before,volumes(u["after_env"]),paths[0].state if paths else None])
    assert len(rows)==899
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/"states.json").write_text(json.dumps(rows))
    print(len(rows),sum(g==p for b,g,p in rows),perf_counter()-start)


if __name__=="__main__":
    main()
