"""Audit encoded inputs for both parent matrices and the continuation."""
from collections import Counter
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
from transformers import AutoTokenizer

from experiments.ray82_audit import inputs, PRIOR
from experiments.ray82_data import ROOT as EXTRA
from experiments.ray83_panels import fresh
from experiments.ray83_data import ROOT, WIDTH, encode
from experiments.v84 import CKPT
from experiments.ray84_data import ROOT as CURRENT, panel


def main():
    CKPT.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(".ettin")
    with ZipFile(ROOT/"data.zip") as z:
        rows = [*inputs(z),*(("rank",d,q) for d,q,_ in panel()),*((family,d,q) for family,d,q,_ in fresh())]
    tasks,docs,qs = map(list,zip(*rows))
    keys = [sha256(row).digest() for row in encode(tok,docs,qs)]
    wanted = set(keys)
    report = dict(eval_pairs=Counter(tasks),checked=0,matches={},digests={})
    for path in (PRIOR/"data.zip",EXTRA/"extra.zip",ROOT/"data.zip",CURRENT/"data.zip"):
        name,meta = ("extra.bin","extra.json") if path.parent==EXTRA else ("train.bin","manifest.json")
        digest = sha256()
        found = set()
        with ZipFile(path) as z, z.open(name) as stream:
            while block := stream.read(16384*(WIDTH+2)*2):
                digest.update(block)
                matrix = np.frombuffer(block,dtype="<u2").reshape(-1,WIDTH+2)
                report["checked"] += len(matrix)
                found.update(wanted.intersection(sha256(row).digest() for row in matrix[:,:WIDTH]))
            assert digest.hexdigest()==json.loads(z.read(meta))["sha256"]
        report["digests"][path.parent.name] = digest.hexdigest()
        report["matches"][path.parent.name] = Counter(k for k,h in zip(tasks,keys) if h in found)
    assert report["checked"]==12400000
    print(report)
    (CKPT/"audit.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
