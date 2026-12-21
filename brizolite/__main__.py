"""Run development baselines or score a model's JSON predictions."""
import argparse
import json
from pathlib import Path

from .baselines import fit
from .data import export, generate
from .metrics import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, default=Path("benchmark-output"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.export:
        export(args.output)
    dev = list(generate("dev"))
    for name in (["external"] if args.predictions else ["prior", "tfidf"]):
        if args.predictions:
            preds = json.loads(args.predictions.read_text())
        else:
            predict = fit(generate("train"), name)
            preds = {r["id"]: predict(r["state"], r["questions"]) for r in dev}
        report = evaluate(dev, preds)
        for suffix, obj in [("report", report), ("predictions", preds)]:
            (args.output / f"{name}.{suffix}.json").write_text(json.dumps(obj, indent=2)+"\n")
        print(name, "DEV", {k: round(v, 4) for k, v in report["macro"].items()})


if __name__ == "__main__":
    main()
