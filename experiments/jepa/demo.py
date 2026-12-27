"""Predict a transition from a single command and three lamp states."""
import argparse
from pathlib import Path
import torch
from safetensors.torch import load_file
from .text import predict,TRAIN,VALUES,FORMS,Transition,embed


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command")
    parser.add_argument("--lamps",nargs=3,default=["copper=off","amber=on","lime=off"])
    parser.add_argument("--seed",type=int,choices=(17,29,43),default=17)
    args = parser.parse_args()
    pairs = [s.lower().partition("=") for s in args.lamps]
    if len({k for k,_,v in pairs})!=3 or any(v not in VALUES or not k for k,_,v in pairs):
        parser.error("Use three distinct name=on or name=off values.")
    torch.set_num_threads(2)
    net = Transition().eval()
    net.load_state_dict(load_file(Path("checkpoints/jepa-pilot")/f"text-{args.seed}.safetensors"))
    ref = [f"The {k} lamp is {v}." for k in TRAIN for v in VALUES]
    commands = [form.format(k) for k in TRAIN for form in FORMS[:3]]
    candidates = [f"The {k} lamp is {v}." for k,_,_ in pairs for v in VALUES]
    z = embed(ref+commands+candidates+[args.command])
    states = (z[-7:-1]-z[:len(ref)].mean(0)).reshape(3,2,-1)
    action = z[-1]-z[len(ref):len(ref)+len(commands)].mean(0)
    x = torch.stack([states[i,VALUES.index(v)] for i,(_,_,v) in enumerate(pairs)])
    future = predict(net,x[None],action[None])[0]
    bits = (future[:,None]-states).square().mean(-1).argmin(-1)
    for (key,_,old),bit in zip(pairs,bits):
        print(f"{key}: {old} -> {VALUES[bit]}")


if __name__=="__main__":
    main()
