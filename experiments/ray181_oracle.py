"""Post-hoc state-only interventions. Every variant receives the true operation ID."""
from experiments.ray181_eval import OUT, read, sha256, json, np, triples, means, SEEDS
from experiments.ray_v181 import torch, Dynamics, load_file


def stats(pred, truth):
    hits = pred==truth[:,1:]
    exact = hits.all(-1)
    changed = (truth[:,1:]!=truth[:,:-1]).any(-1)
    return dict(slot=hits.mean(),final=exact[:,-1].mean(),all_steps=exact.all(1).mean(),
                changed=exact[changed].mean(),causal_pair=exact[:,-1].reshape(-1,2).all(1).mean(),
                by_step={str(j+1):exact[:,j].mean() for j in range(6)})


@torch.inference_mode()
def evaluate():
    path = OUT.parent/'prism-v0.11/jepa.safetensors'
    assert sha256(path.read_bytes()).hexdigest()==read(OUT/'data.json')['prism']
    weights = load_file(str(path))
    model = Dynamics('jepa',weights['bank']).eval()
    model.load_state_dict(weights)
    # Omit the paraphrase since the first causal text turn is identical.
    idx = np.flatnonzero(np.arange(720)%3!=1)
    data = list(triples())
    truth,actions = [np.asarray(col)[idx] for col in list(zip(*data))[1:]]
    assert len({data[i][0][1] for i in idx})==len(idx)
    def rollout(initial,roles):
        commands = torch.from_numpy(np.concatenate([actions[:,:,:1],roles],axis=-1))
        trajectory = model(torch.from_numpy(initial),commands,hard=True)[1]
        return stats(trajectory.argmax(-1).numpy(),truth)
    initial,roles = truth[:,0],actions[:,:,1:]
    report = dict(stories=len(idx),gold=rollout(initial,roles),
                  copy=stats(np.repeat(initial[:,None],6,axis=1),truth))
    for key in ('base','know'):
        name = key+'-diagnostics.json'
        assert sha256((OUT/name).read_bytes()).hexdigest()==read(OUT/'checksums.json')[name]
        diag = read(OUT/name)
        result = {}
        for arm in ('plain','prism'):
            runs = []
            for seed in SEEDS:
                z = diag[f'{arm}-{seed}']
                s = np.array(z['slots'])[idx,0]
                r = np.array(z['roles'])[idx]
                runs.append(dict(predicted_initial=rollout(s,roles),predicted_roles=rollout(initial,r),
                                 predicted_both=rollout(s,r),exact_initial=(s==initial).all(1).mean()))
            result[arm] = dict(seeds=list(SEEDS),runs=runs,mean=means(runs))
        report[key] = result
    (OUT/'oracle.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return report


if __name__=='__main__':
    evaluate()
