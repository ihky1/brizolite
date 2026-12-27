"""Predict a bounded inventory trajectory without running the simulator."""
from argparse import ArgumentParser

from experiments.prism06_data import parse
from experiments.vprism06 import load, predict

EXAMPLE = ("Depot: Rome 2, Paris 1, London 0, Berlin 1. Add 1 to Rome. "
           "Move 3 from Rome to Paris. Move 4 from Paris to London.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("text",nargs="?",default=EXAMPLE)
    parser.add_argument("--arm",choices=("ce","jepa"),default="ce")
    args = parser.parse_args()
    try:
        names,state,_ = parse(args.text)
    except ValueError as exc:
        parser.error(f"{exc}. Example: {EXAMPLE}")
    history = predict(load(args.arm),[args.text])[0].tolist()
    print("Initial",dict(zip(names,state)))
    for command,counts in zip(args.text.strip().rstrip(".").split(". ")[1:],history):
        print(command,dict(zip(names,counts)))


if __name__=="__main__":
    main()
