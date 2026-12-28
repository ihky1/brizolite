"""Frozen v0.7 on verbatim Alchemy commands with deterministic reference adapters."""
import json
from collections import Counter
import torch

from experiments.prism07_demo import Prism
from experiments.prism07_model import features, WORD
from experiments.prism07_data import UNARY
from experiments.prism08_data import COMMON, ORD, ROOT
from experiments.vprism08 import CKPT


def aliases(objects):
    result = {"last":6}
    counts = Counter(token for obj in objects for token in obj.split()[2:])
    for i,desc in enumerate(objects):
        result[ORD[i]] = i
        result[str(i+1)+("st","nd","rd","th","th","th","th")[i]] = i
        for color in desc.split()[2:]:
            if counts[color]==1:
                result[color]=i
    return result


def decode(row,op,scores):
    index = aliases(row["objects"])
    mentions = [(j,index[w]) for j,w in enumerate(WORD.findall(row["text"].lower())) if w in index]
    if not mentions:
        return None
    if op in UNARY:
        a = max(mentions,key=lambda x:scores[0][x[0]])[1]
        return [op,a,a]
    choices = [(scores[0][i]+scores[1][j],a,b) for i,a in mentions for j,b in mentions if a!=b]
    if choices:
        _,a,b = max(choices)
        return [op,a,b]
    return None


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    model = Prism("ettin","ce")
    rows = [r for r in json.loads((ROOT/"ground.json").read_text())["test"]
            if r["kind"]=="alchemy" and r["label"][0] in COMMON]
    out = []
    for i in range(0,len(rows),64):
        group = rows[i:i+64]
        usable = [r for r in group if 0<len(WORD.findall(r["text"]))<=40]
        op,ptr = model.binder(*features([r["text"] for r in usable],model.encoder,model.vocab,"cpu"))
        predictions = iter(decode(r,k,p) for r,k,p in zip(usable,op.argmax(1).tolist(),ptr.tolist()))
        for r in group:
            out.append(next(predictions) if r in usable else None)
    stats = dict(count=len(out),accepted=sum(x is not None for x in out),
                 correct=sum(r["label"]==p for r,p in zip(rows,out,strict=True)))
    print(stats)
    CKPT.mkdir(exist_ok=True,parents=True)
    (CKPT/"legacy.json").write_text(json.dumps(stats,indent=2)+"\n")
    (ROOT/"legacy_preds.json").write_text(json.dumps(out))


if __name__=="__main__":
    main()
