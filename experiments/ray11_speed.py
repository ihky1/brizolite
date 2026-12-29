"""Fresh process per checkpoint. Local checkpoint load excludes Python imports."""
import json
import resource
import sys
import platform
from time import perf_counter
import numpy as np
import torch
from experiments.ray_v104 import model
from experiments.ray_v11 import restore,ROOT
from experiments.ray10_eval import validation


@torch.inference_mode()
def measure(arm):
    torch.set_num_threads(1)
    pairs = [(r['premise'],r['hypothesis']) for r in validation('RTE')[0][:276]]
    start = perf_counter()
    net = model('control') if arm=='parent' else restore(arm)
    out = dict(load_seconds=perf_counter()-start,device=platform.machine(),threads=1,
               batch=8,warmup=4,measured=32,system=platform.system())
    for depth in ([0] if arm=='parent' else [3,0]):
        net.depth = depth
        times = []
        for i in range(36):
            j = (i*8)%256
            start = perf_counter()
            net.score(pairs[j:j+8])
            times.append((perf_counter()-start)*1000)
        out[f'depth{depth}_ms'] = np.percentile(times[4:],[50,95]).tolist()
    out['peak_rss_native'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (ROOT/f'{arm}-speed.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    measure(sys.argv[1])
