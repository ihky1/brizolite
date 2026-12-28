"""Language grounding on seven beakers. Explicitly abstain without changing state."""
import argparse
import json
from statistics import median, quantiles
from time import perf_counter_ns

import torch
from safetensors.torch import load_file
from experiments.prism08_data import ROOT, MIX, ORD, COLORS, volumes, history, inventory
from experiments.prism08_guard import unresolved
from experiments.vprism08 import CKPT, Ground, decode, prepare


def apply_event(state,act):
    op,i,j = act
    out = list(state)
    if op in (0,1) and i!=j and len(out[i])==op+1 and len(out[i])+len(out[j])<=4:
        out[j] += out[i][::-1]
        out[i] = ""
    elif op in (6,7,11,12) and i==j:
        n = {6:1,7:2,11:3,12:4}[op]
        if len(out[i])<n:
            return None
        out[i] = out[i][:-n]
    elif op==MIX and i==j and len(set(out[i]))>1:
        out[i] = "b"*len(out[i])
    else:
        return None
    return out


class Language:
    def __init__(self,arm="tuned"):
        self.model = Ground(arm=="tuned").eval()
        weights = load_file(CKPT/f"{arm}.safetensors")
        expected = {k for k,p in self.model.named_parameters() if p.requires_grad}
        if set(weights)!=expected:
            raise ValueError("Unexpected checkpoint")
        self.model.load_state_dict(weights,strict=False)
        self.threshold = json.loads((CKPT/"results.json").read_text())[arm]["threshold"]

    @torch.inference_mode()
    def infer(self,rows):
        pred,confidence,bad = decode(*self.model(*prepare(self.model.tokenizer,rows)))
        return list(zip(pred.tolist(),confidence.tolist(),bad.tolist()))

    def locate(self,objects,text):
        if not 2<=len(objects)<=16:
            raise ValueError("Supply 2–16 objects in color shape size row column format.")
        (act,c,bad), = self.infer([dict(text=text,objects=objects,past="")])
        return None if bad or act[0]!=15 else (act[1],c)

    def advance(self,state,past,text):
        if not text.strip() or unresolved(text,inventory(state),past):
            return None
        (act,confidence,bad), = self.infer([dict(text=text,objects=inventory(state),past=past)])
        after = apply_event(state,act)
        if bad or confidence<self.threshold or after is None:
            return None
        return after,history(text,act),confidence


def rollout(model):
    scenes = json.loads((ROOT/"test.json").read_text())
    states = [volumes(r["initial_env"]) for r in scenes]
    past = [""]*len(scenes)
    active = set(range(len(scenes)))
    perfect = set(active)
    scores = []
    for t in range(5):
        ids = sorted(active)
        rows = [dict(text=scenes[i]["utterances"][t]["instruction"],past=past[i],
                     objects=inventory(states[i])) for i in ids]
        outputs = [o for j in range(0,len(ids),32) for o in model.infer(rows[j:j+32])]
        correct = 0
        for i,(act,c,bad) in zip(ids,outputs,strict=True):
            new = apply_event(states[i],act)
            if bad or new is None or c<model.threshold:
                active.remove(i)
                perfect.discard(i)
                continue
            states[i] = new
            past[i] = history(scenes[i]["utterances"][t]["instruction"],act)
            if new==volumes(scenes[i]["utterances"][t]["after_env"]):
                correct+=1
            else:
                perfect.discard(i)
        scores.append(dict(accepted=len(active),exact=correct,full_path=len(perfect)))
    return dict(count=len(scenes),steps=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("frozen","tuned"),default="tuned")
    parser.add_argument("--state",default="rrr,gg,_,y,pp,_,o")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("instructions",nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.check:
        result = {}
        for arm in ("frozen","tuned"):
            model = Language(arm)
            result[arm] = rollout(model)
            times = []
            rows = json.loads((ROOT/"ground.json").read_text())["test"][:276]
            torch.set_num_threads(1)
            for i,r in enumerate(rows):
                start = perf_counter_ns()
                model.infer([r])
                if i>=20:
                    times.append((perf_counter_ns()-start)/1e6)
            torch.set_num_threads(4)
            result[arm].update(p50=median(times),p95=quantiles(times,n=100,method="inclusive")[94])
            print(arm,result[arm])
        (CKPT/"rollout.json").write_text(json.dumps(result,indent=2)+"\n")
        return
    model = Language(args.arm)
    state = ["" if s=="_" else s for s in args.state.split(",")]
    if len(state)!=7 or any(len(s)>4 or set(s)-set(COLORS) for s in state):
        parser.error("Expected seven comma-separated beakers with 0–4 color codes each")
    past = ""
    print("Start",state)
    for text in args.instructions or ["Remove one unit from the first beaker.","Remove one unit from it."]:
        out = model.advance(state,past,text)
        if out is None:
            print("Abstained. State unchanged.",text)
            break
        state,past,c = out
        print(past,state,round(c,3))


if __name__=="__main__":
    main()
