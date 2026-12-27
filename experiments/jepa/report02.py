"""Summarize seed variation without treating repeated commands as independent trials."""
import json
from pathlib import Path
from statistics import mean, stdev


def main():
    data = json.loads(Path("checkpoints/jepa-v0.2/results.json").read_text())
    print(data["gpu"], data["encoder"], data["predictor"])
    print("seconds", sum(r["seconds"] for r in data["runs"]))
    print("variants split exact changed ± sd noop updated retained (%)")
    for n in sorted({r["variants"] for r in data["runs"]}):
        rows = [r for r in data["runs"] if r["variants"] == n]
        for split in ("copy", "known", "paraphrase", "followup"):
            def avg(key):
                return mean(r[split][key] for r in rows)*100
            sd = stdev(r[split]["changed"] for r in rows)*100
            print(n, split, f"{avg('exact'):.2f} {avg('changed'):.2f} ± {sd:.2f}",
                  f"{avg('noop'):.2f} {avg('updated'):.2f} {avg('retained'):.2f}")
        for split in ("paraphrase", "followup"):
            scores = {op: mean(r[split]["operations"][op]["changed"] for r in rows)
                      for op in rows[0][split]["operations"]}
            print(split, "zero", [op for op, score in scores.items() if score == 0])


if __name__ == "__main__":
    main()
