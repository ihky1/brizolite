"""One natural instruction per argument. Keep the state structured and inspect each prediction."""
import argparse
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

import torch
from safetensors.torch import load_file

from brizolite.nano import Nano
from experiments.prism07_data import OPS, WORD, scenarios
from experiments.prism07_model import Binder, Dynamics, features, resolve, constrained

ROOT = Path("checkpoints/prism-v0.7")


class Prism:
    def __init__(self,mode="ettin",arm="ce"):
        self.encoder = Nano(".ettin").eval() if mode=="ettin" else None
        self.vocab = json.loads((ROOT/"vocab.json").read_text())
        self.binder = Binder(mode,len(self.vocab)+2).eval()
        self.binder.load_state_dict(load_file(ROOT/f"{mode}.safetensors"))
        weights = load_file(ROOT/f"{arm}.safetensors")
        self.world = Dynamics(arm,weights["bank"]).eval()
        self.world.load_state_dict(weights)

    @torch.inference_mode()
    def apply(self,state,text,mask=False):
        names = list(state)
        if not (2<=len(names)<=16 and all(WORD.fullmatch(k) for k in names)
                and all(type(n) is int and 0<=n<=7 for n in state.values())):
            raise ValueError("Use 2–16 single-word names and integer counts from 0 to 7")
        op,ptr = self.binder(*features([text],self.encoder,self.vocab,"cpu"))
        ids = [int(op.argmax()),*ptr[0].argmax(1).tolist()]
        action = constrained(names,text,ids[0],ptr[0].tolist()) if mask else resolve(names,text,ids)
        if action is None:
            return None
        k,a,b = action
        _,p = self.world(torch.tensor([list(state.values())]),torch.tensor([[action]]),hard=True)
        return (OPS[k],names[a],names[b]),dict(zip(names,p[0,0].argmax(1).tolist()))


def benchmark():
    torch.set_num_threads(1)
    report = {}
    cases = []
    for names,s,_,seq in scenarios(8,count=16,length=16,held=True):
        cases.extend((dict(zip(names,s)),r.text) for r in seq)
    timings = {}
    for mode in ("linear","ettin"):
        for arm in ("ce","jepa"):
            model = Prism(mode,arm)
            times = {}
            for i,(state,text) in enumerate(cases[:32]+cases):
                start = perf_counter_ns()
                result = model.apply(state,text)
                elapsed = (perf_counter_ns()-start)/1e6
                if i>=32 and result is not None:
                    times[i] = elapsed
            timings[mode+"-"+arm] = times
            report[mode+"-"+arm] = dict(valid=len(times),total=len(cases),p50_ms=median(times.values()),
                                         p95_ms=quantiles(times.values(),n=100,method="inclusive")[94])
    shared = set.intersection(*(set(t) for t in timings.values()))
    for key,times in timings.items():
        subset = [times[i] for i in shared]
        report[key].update(common=len(subset),common_p50_ms=median(subset),
                           common_p95_ms=quantiles(subset,n=100,method="inclusive")[94])
    print(report)
    (ROOT/"latency.json").write_text(json.dumps(report,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("linear","ettin"),default="ettin")
    parser.add_argument("--arm",choices=("ce","jepa"),default="ce")
    parser.add_argument("--state",type=json.loads,default={"Rome":4,"Paris":1,"London":0})
    parser.add_argument("--mask",action="store_true")
    parser.add_argument("--bench",action="store_true")
    parser.add_argument("commands",nargs="*")
    args = parser.parse_args()
    if args.bench:
        return benchmark()
    model = Prism(args.mode,args.arm)
    state = args.state
    for cmd in args.commands or ["Please move 2 from Rome to Paris.", "Make London match Paris."]:
        result = model.apply(state,cmd,args.mask)
        if result is None:
            parser.error(f"Could not bind objects in {cmd!r}")
        action,state = result
        print(cmd,action,state)


if __name__=="__main__":
    main()
