"""Exploratory error attribution on the locked wording panel."""
import json
from collections import Counter
import torch
from experiments.ray93_eval import fresh, SEEDS, Control, Decomposer, OUT, VOCAB, evaluate


def main():
    torch.set_num_threads(1)
    rows = dict(fresh())["wording"]
    report = {}
    for version,cls in [("v92",Control),("v93",Decomposer)]:
        counts = {q:Counter() for q in ["qualify_or","only_and","rule_out","neither_nor"]}
        for seed in SEEDS:
            model = cls("parser",seed).restore(seed)
            outputs = model.infer([q for q,p in rows])
            for i,((q,p),(m,tokens)) in enumerate(zip(rows,outputs)):
                counter = list(counts.values())[i%4]
                counter["n"] += 1
                leaves = sorted(t for t in tokens if t in VOCAB[1:7])
                expected = sorted(VOCAB[t] for t in p[:2])
                counter["exact"] += int(m==evaluate(p))
                counter["correct_atoms_wrong_mask"] += int(m!=evaluate(p) and leaves==expected)
                counter["wrong_atoms_wrong_mask"] += int(m!=evaluate(p) and leaves!=expected)
                counter["empty"] += int(m==0)
        report[version] = counts
    (OUT/"diagnosis.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
