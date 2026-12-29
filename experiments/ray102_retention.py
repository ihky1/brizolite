"""Re-evaluate the exact grouped Core-10.1 natural holdout on all three heads."""
import json
from zipfile import ZipFile
from collections import defaultdict
import torch
from experiments.ray_v102 import CKPT,Decision,ARMS,replay_split
from experiments.ray_v101 import Judgment


def main():
    torch.set_num_threads(4)
    with ZipFile('runs/ray102/data.zip') as archive:
        rows = [r for r in json.loads(archive.read('natural.json')) if replay_split(r)==0]
    out = {}
    for key in ('core101',*ARMS):
        net = Judgment().load() if key=='core101' else Decision(key).load()
        by_task = defaultdict(list)
        for p,(_,_,_,label,task) in zip(net.rate(rows),rows,strict=True):
            by_task[task].append(((p>.5)==bool(label),(p-label)**2))
        summary = {k:dict(n=len(v),accuracy=sum(a for a,b in v)/len(v),brier=sum(b for a,b in v)/len(v))
                   for k,v in by_task.items()}
        out[key] = dict(tasks=summary,macro=sum(v['accuracy'] for v in summary.values())/len(summary))
        print(key,out[key]['macro'],flush=True)
        del net
    (CKPT/'retention.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
