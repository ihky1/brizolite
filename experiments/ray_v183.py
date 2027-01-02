"""Matched archived-head inference and semantic quartet supervision."""
from experiments.ray_v182 import (torch, F, np, Ground, Path, os, json, verify, load_file, run, gc)


def contrast(stage,outputs,ptr):
    if stage not in (5,6,8):
        return 0.
    # Each quartet contains two voices of A→B followed by two of B→A.
    # Compare scores at entity positions, independent of their word order.
    role = outputs[2]
    true = role.gather(2,ptr.unsqueeze(-1)).squeeze(-1)
    other = role.gather(2,ptr.flip(1).unsqueeze(-1)).squeeze(-1)
    margins = (true-other).reshape(-1,2,2,2)
    aligned = margins.sigmoid()
    voice = (aligned[:,:,0]-aligned[:,:,1]).square().mean()
    signed = margins[:,0]+margins[:,1]
    return .25*F.relu(3-margins).mean()+.25*F.relu(6-signed).mean()+voice


@torch.no_grad()
def baseline(key,seed,feat,valid,out):
    name = f'{key}-{seed}.safetensors'
    path = Path('prior')/name
    verify(path,json.loads(Path('prior.json').read_text())[name])
    net = Ground(feat.size(2))
    net.load_state_dict(load_file(str(path)))
    net.cuda().eval()
    scores = [net(x,m) for x,m in zip(feat.split(256),valid.split(256))]
    arrays = [torch.cat(a).cpu().numpy() for a in zip(*scores)]
    np.savez_compressed(out/f'prior-{key}-{seed}.npz',intent=arrays[0],tags=arrays[1],roles=arrays[2])


if __name__=='__main__':
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True,exist_ok=True)
    read = lambda k:json.loads(Path(k+'.json').read_text())
    audit = read('data')
    for f,digest in audit['hashes'].items():
        verify(Path(f),digest)
    torch.backends.cuda.enable_cudnn_sdp(False)
    for key in ('ettin','base','know'):
        run(key,out,read,audit,contrast,baseline)
        gc.collect()
        torch.cuda.empty_cache()
