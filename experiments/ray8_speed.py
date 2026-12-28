"""One process per release. Offline model load, full request time and peak resident memory."""
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns

import numpy as np
import torch

from brizolite.v3 import NanoV3
from experiments.ray8_eval import DATA
from experiments.v8 import CKPT, Ray


def main(old):
    if "--v81" in sys.argv:
        from experiments.v81 import Generalist as version, CKPT as dest
        output = "speed-v81.json"
    else:
        version,dest = Ray,CKPT
        output = "speed-v65.json" if old else "speed-v8.json"
    if "--v8-control" in sys.argv:
        from experiments.v81 import CKPT as dest

    torch.set_num_threads(1)
    rows = [json.loads(line) for line in (DATA/"boolq.jsonl").read_text().splitlines()[:276]]
    start = perf_counter_ns()
    model = (NanoV3("joint",".ettin").restore(Path("checkpoints/nano-v6.5/semantic/joint-17.safetensors"))
             if old else version().restore())
    result = dict(load_ms=(perf_counter_ns()-start)/1e6)
    for count in (1,8):
        elapsed = []
        for i,row in enumerate(rows):
            questions = [rows[(i+j)%len(rows)]["question"]+"?" for j in range(count)]
            doc = row["passage"]
            start = perf_counter_ns()
            if old:
                def trim(text,n):
                    return model.tokenizer.decode(model.tokenizer(text,add_special_tokens=False).input_ids[:n])
                schema = {str(j):dict(type="noul",instructions=trim(q,37),
                                      criteria={"Yes":"Yes","No":"No"},open_set=False)
                          for j,q in enumerate(questions)}
                model.predict(trim(doc,72),schema)
            else:
                model.score([doc]*count,questions)
            if i>=20:
                elapsed.append((perf_counter_ns()-start)/1e6)
        result[f"ms_{count}"] = np.percentile(elapsed,[50,95]).tolist()
    result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    print(result)
    (dest/output).write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main("--baseline" in sys.argv)
