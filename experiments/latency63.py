"""One isolated macOS process per model. Keep the v6.2 request distribution."""
import json
import os
import resource
import subprocess
import sys
from random import Random


def rss():
    return int(subprocess.check_output(["ps","-o","rss=","-p",str(os.getpid())]))/1024


def worker(arm):
    import torch
    from experiments.latency62 import measure
    from experiments.v63 import NanoV3, PATHS, OUT, generate
    torch.set_num_threads(2)
    rows = list(generate("transfer"))
    groups = Random(62).sample([rows[i:i+8] for i in range(0,len(rows),8)],130)
    before = rss()
    model = NanoV3("joint",PATHS[arm]).restore(OUT/arm/"joint-17.safetensors")
    with torch.inference_mode():
        timing = measure(model.predict,groups)
    result = dict(ms=timing,params=sum(p.numel() for p in model.parameters()),
                  tuned=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  weights_mib=sum(p.numel()*p.element_size() for p in model.parameters())/2**20,
                  baseline_mib=before,warm_mib=rss(),peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                  torch=torch.__version__)
    print(json.dumps(result))


def main():
    from pathlib import Path
    if sys.platform!="darwin":
        raise RuntimeError("RSS units and CPU identification are specific to macOS")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    report = dict(cpu=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
                  threads=2,warmup=10,samples=120,seed=17)
    for arm in ("nano","17m","68m"):
        output = subprocess.check_output([sys.executable,"-m","experiments.latency63",arm],text=True)
        report[arm] = json.loads(output)
        print(arm,report[arm],flush=True)
    Path("runs/v63/latency.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    if len(sys.argv)==2:
        worker(sys.argv[1])
    else:
        main()
