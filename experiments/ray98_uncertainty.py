"""Resample validation questions jointly across matched runs."""
import json
import numpy as np
from experiments.ray_v98 import CKPT


def intervals(report):
    rng = np.random.default_rng(98)
    result = {}
    for task in ('RTE','COPA'):
        def per_item(arm):
            return np.mean([r[task]['correct'] for r in report[arm]['external']],axis=0)
        diff = per_item('core')-per_item('68m_base')
        draws = rng.choice(diff,(5000,len(diff))).mean(1)
        result[task] = dict(delta=float(diff.mean()),ci=np.percentile(draws,[2.5,97.5]).tolist())
    return result


if __name__=='__main__':
    data = intervals(json.loads((CKPT/'summary.json').read_text()))
    (CKPT/'external-ci.json').write_text(json.dumps(data,indent=2))
