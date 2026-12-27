"""Show direct and recursive predictions, then compare them with the simulator."""
import argparse
from experiments.prism05_data import TRAIN_WORLDS, NEW_WORLDS, OPS, trace
from experiments.prism03_data import WORLDS, command, state_text
from experiments.vprism05 import ARMS, load, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=ARMS,default="ce")
    parser.add_argument("--world",type=int,choices=TRAIN_WORLDS+NEW_WORLDS,default=8)
    parser.add_argument("--state",type=int,nargs=4,choices=range(8),default=[2,1,0,1])
    parser.add_argument("actions",nargs="*",help="One quoted English command per argument")
    args = parser.parse_args()
    w = args.world
    names = WORLDS[w][1].split()
    if args.actions:
        choices = {command(w,a).lower().rstrip("."):a for a in OPS}
        try:
            path = [choices[text.strip().lower().rstrip(".")] for text in args.actions]
        except KeyError as exc:
            parser.error(f"Unknown action {exc}. Use add/remove 1–2 or move 1–4 with {names}.")
    else:
        path = [("add",0,0,1),("move",0,1,3),("move",1,2,4)]
    if len(path)>8:
        parser.error("Demo supports up to 8 actions.")
    bundle = load(args.model)
    initial = tuple(args.state)
    print(state_text(w,initial))
    direct = predict(bundle,[(w,initial,path)])[0].tolist()
    state = initial
    for action, actual in zip(path,trace(initial,path)):
        state = tuple(predict(bundle,[(w,state,(action,))])[0].tolist())
        print(f"{command(w,action):35} predicted {state}   actual {actual}")
    print("Direct final prediction",tuple(direct))


if __name__=="__main__":
    main()
