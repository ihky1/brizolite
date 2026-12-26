"""Warm local CPU response latency. Includes tokenization and score conversion."""
import json
import os
from random import Random
import subprocess
from time import perf_counter_ns

import numpy as np
import torch

from experiments.nli61 import AutoTokenizer, AutoModelForSequenceClassification, MODELS, generate
from experiments.v62 import BASE, OUT
from brizolite.v3 import NanoV3


def nli_predict(name, rev):
    opts = dict(revision=rev, local_files_only=True, token=False)
    tok = AutoTokenizer.from_pretrained(name, **opts)
    net = AutoModelForSequenceClassification.from_pretrained(name, use_safetensors=True, **opts).eval()
    labels = {v.lower():i for i,v in net.config.id2label.items()}
    keys = [labels["entailment"], labels["contradiction"]]

    def predict(state, qs):
        claims = [q["instructions"].removeprefix("Is this true? ") for q in qs.values()]
        inputs = tok([state]*len(qs), claims, padding=True, return_tensors="pt")
        return net(**inputs).logits[:,keys].softmax(-1).tolist()
    return predict


def measure(predict, groups):
    result = {}
    for count in (1,8):
        timings = []
        for i,group in enumerate(groups):
            selected = group if count==8 else [group[i%8]]
            questions = {r["op"]:r["questions"]["logic"] for r in selected}
            state = group[0]["state"]
            start = perf_counter_ns()
            answer = predict(state, questions)
            elapsed = (perf_counter_ns()-start)/1e6
            assert len(answer)==count
            if i>=10:
                timings.append(elapsed)
        result[count] = dict(p50=float(np.median(timings)),p95=float(np.percentile(timings,95)))
    return result


@torch.inference_mode()
def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(2)
    rows = list(generate("transfer"))
    groups = Random(62).sample([rows[i:i+8] for i in range(0,len(rows),8)], 130)
    cpu = subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip()
    report = dict(cpu=cpu,torch=torch.__version__,threads=2,warmup=10,samples=120,ms={})
    for kind in ("reader","joint"):
        model = NanoV3(kind,".ettin")
        for version,folder in (("v61",BASE),("v62",OUT/"tables")):
            model.restore(folder/f"{kind}-17.safetensors")
            report["ms"][version+" "+kind] = measure(model.predict, groups)
        del model
    for name,rev in MODELS.items():
        report["ms"][name] = measure(nli_predict(name,rev), groups)
    (OUT/"latency.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
