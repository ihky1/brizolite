"""Online constrained search. Alternate states are hypotheses, never external actions."""
import argparse
from dataclasses import dataclass
import json
from math import log

import torch
from safetensors.torch import load_file

from experiments.prism08_data import ABSTAIN, history, inventory
from experiments.prism08_demo import Language, apply_event
from experiments.vprism08 import prepare
from experiments.vprism09 import CKPT


def load(arm):
    reader = Language()
    if arm != "v08":
        weights = load_file(CKPT/f"{arm}.safetensors")
        if set(weights) != {k for k,p in reader.model.named_parameters() if p.requires_grad}:
            raise ValueError("Unexpected checkpoint")
        reader.model.load_state_dict(weights, strict=False)
        reader.threshold = json.loads((CKPT/"results.json").read_text())[arm]["threshold"]
    return reader


@dataclass
class Path:
    state: list
    past: str = ""
    score: float = 0.


def legal(state):
    for i, contents in enumerate(state):
        if not contents:
            continue
        for op in (6,7,11,12,13):
            act = [op,i,i]
            if (nxt := apply_event(state,act)) is not None:
                yield act,nxt
        if len(contents) <= 2:
            for j in range(7):
                act = [len(contents)-1,i,j]
                if (nxt := apply_event(state,act)) is not None:
                    yield act,nxt


def advance(paths, scores, text, width=4):
    """Return paths, source rank, raw invalid flag and optional clarification."""
    candidates = []
    raw_invalid = False
    for rank,(path,(op,a,b)) in enumerate(zip(paths,scores,strict=True)):
        k = max(range(len(op)), key=op.__getitem__)
        i = max(range(7), key=a.__getitem__)
        j = max(range(7), key=b.__getitem__) if k < 4 else i
        if k == ABSTAIN:
            if rank == 0:
                return [],None,False,"Which beaker do you mean? Please repeat with its position."
            continue
        if rank == 0:
            raw_invalid = apply_event(path.state,[k,i,j]) is None
        for act,nxt in legal(path.state):
            code,src,dst = act
            score = path.score + op[code] + a[src] + (b[dst] if code < 4 else 0)
            candidates.append((score,rank,act,nxt))
    candidates.sort(key=lambda c:-c[0])
    if not candidates or candidates[0][0]-paths[0].score < log(.01):
        return [],None,raw_invalid,"Please restate the action, amount and beaker positions."
    out = [Path(nxt,history(text,act),score) for score,_,act,nxt in candidates[:width]]
    return out,candidates[0][1],raw_invalid,None


@torch.inference_mode()
def batch(reader, groups, texts, width=4):
    rows = [dict(objects=inventory(p.state),past=p.past,text=text)
            for paths,text in zip(groups,texts,strict=True) for p in paths]
    scores = []
    for i in range(0,len(rows),64):
        op,ptr = reader.model(*prepare(reader.model.tokenizer,rows[i:i+64]))
        a,b = ptr.log_softmax(-1).unbind(1)
        scores.extend(zip(op.log_softmax(-1).tolist(),a.tolist(),b.tolist()))
    offset = 0
    for paths,text in zip(groups,texts):
        yield advance(paths,scores[offset:offset+len(paths)],text,width)
        offset += len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=["v08","repeat","expanded"],default="expanded")
    parser.add_argument("instructions",nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    reader = load(args.arm)
    paths = [Path(["rrr","gg","","y","rr","","o"])]
    for text in args.instructions or ["Remove one from the red beaker.",
                                      "Remove one from the first beaker.","Remove one unit from it."]:
        new,rank,invalid,question = next(batch(reader,[paths],[text]))
        print(text)
        if question:
            print(question)
            continue
        if rank:
            print("Revised previous hypothesis", paths[rank].state)
        if invalid:
            print("Rejected an impossible action")
        paths = new
        print(paths[0].past,paths[0].state)


if __name__ == "__main__":
    main()
