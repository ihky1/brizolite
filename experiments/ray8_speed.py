"""One process per release. Offline model load, full request time and peak resident memory."""
import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--v84",choices=("parent","student"))
    modes.add_argument("--v83",choices=("parent","student"))
    modes.add_argument("--v82",choices=("control","prism"))
    modes.add_argument("--v81",action="store_true")
    modes.add_argument("--baseline",action="store_true")
    modes.add_argument("--v8-control",action="store_true")
    parser.add_argument("--v82-control",action="store_true",help="Save the v8.1 baseline in the v8.2 directory")
    args = parser.parse_args()
    if args.v82_control and not args.v81:
        parser.error("--v82-control requires --v81")
    old = args.baseline
    if args.v84:
        from experiments.v84 import Rules as version, CKPT as dest
        if args.v84=="parent":
            from experiments.v83 import Semantic as version
        output = "speed-v83.json" if args.v84=="parent" else "speed-v84.json"
    elif args.v83:
        from experiments.v83 import Semantic as version, CKPT as dest
        if args.v83=="parent":
            from experiments.v82 import Preserved as version
        output = "speed-v82.json" if args.v83=="parent" else "speed-v83.json"
    elif args.v82:
        from experiments.v82 import Preserved as version, CKPT as dest
        output = f"speed-{args.v82}.json"
    elif args.v81:
        from experiments.v81 import Generalist as version, CKPT as dest
        output = "speed-v81.json"
        if args.v82_control:
            from experiments.v82 import CKPT as dest
    else:
        version,dest = Ray,CKPT
        output = "speed-v65.json" if old else "speed-v8.json"
        if args.v8_control:
            from experiments.v81 import CKPT as dest

    torch.set_num_threads(1)
    rows = [json.loads(line) for line in (DATA/"boolq.jsonl").read_text().splitlines()[:276]]
    start = perf_counter_ns()
    if old:
        model = NanoV3("joint",".ettin").restore(Path("checkpoints/nano-v6.5/semantic/joint-17.safetensors"))
    elif args.v82:
        model = version().restore(arm=args.v82)
    else:
        model = version().restore()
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
    main()
