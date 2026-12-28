"""Audit encoded training pairs against evaluation inputs even when heads differ."""
from collections import Counter
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
from transformers import AutoTokenizer

from experiments.ray8_eval import DATA, retrieval
from experiments.ray8_external import validation
from experiments.ray81_data import ROOT, N, WIDTH, encode
from experiments.v81 import CKPT


def sources(archive):
    for line in (DATA/"boolq.jsonl").read_text().splitlines():
        r = json.loads(line)
        yield "boolq",r["passage"],r["question"]+"?"
    for r in json.loads(archive.read("cal.json")):
        yield "calibration",r["passage"],r["question"]+"?"
    for pairs,_,_ in retrieval(DATA/"scifact.zip"):
        for doc,query in pairs:
            yield "scifact",doc,query
    for r in validation("RTE"):
        yield "rte",r["premise"],"Does the text imply this? "+r["hypothesis"]
    for r in validation("COPA"):
        for key in ("choice1","choice2"):
            yield "copa",r["premise"],"Which is the more likely "+r["question"]+"? Candidate: "+r[key]


def main():
    tok = AutoTokenizer.from_pretrained(".ettin")
    with ZipFile(ROOT/"data.zip") as archive:
        tasks,docs,qs = map(list,zip(*sources(archive)))
        keys = [sha256(row).digest() for row in encode(tok,docs,qs)]
        wanted = set(keys)
        found = set()
        digest = sha256()
        rows = 0
        with archive.open("train.bin") as f:
            while block := f.read(8192*(WIDTH+2)*2):
                digest.update(block)
                matrix = np.frombuffer(block,dtype="<u2").reshape(-1,WIDTH+2)
                rows += len(matrix)
                found.update(wanted.intersection(sha256(row).digest() for row in matrix[:,:WIDTH]))
        assert rows==N and digest.hexdigest()==json.loads(archive.read("manifest.json"))["sha256"]
    report = dict(checked=rows,eval_pairs=Counter(tasks),
                  matches=Counter(task for task,k in zip(tasks,keys) if k in found))
    print(report)
    (CKPT/"audit.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
