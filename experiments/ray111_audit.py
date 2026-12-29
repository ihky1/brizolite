"""Audit teacher labels on training rows separately from transfer."""
from collections import defaultdict
from hashlib import sha256
import json
import numpy as np
from safetensors.numpy import load_file
from experiments.ray111_data import generate
from pathlib import Path


def main():
    root = Path('checkpoints/ray-v11.1')
    train = json.loads((root/'training.json').read_text())
    groups = list(generate())
    assert sha256(json.dumps([p for g in groups for p in g]).encode()).hexdigest()==train['digest']
    assert train['teacher_rows']==len(groups)*4
    p = load_file(root/'teacher.safetensors')['soft'].reshape(-1,4)
    rows = defaultdict(list)
    for i,g in enumerate(groups):
        q = g[0][1]
        rows['badge' if i%6==0 else 'stars' if i%6==1 else q].append(i)
    out = {}
    for key,ids in rows.items():
        ok = (p[ids]>.5)==[True,False,False,True]
        out[key] = dict(groups=len(ids),accuracy=float(ok.mean()),complete=float(ok.all(1).mean()))
    (root/'teacher-audit.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
    for k in sorted(out,key=lambda v:out[v]['accuracy'])[:5]+['badge','stars']:
        print(k,out[k])


if __name__=='__main__':
    main()
