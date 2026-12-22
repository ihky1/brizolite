"""Generate the v4 / v4.1 comparison from the matched evaluation."""
import json
from statistics import mean

from experiments.chart_v4 import ROOT, chart

OUT = ROOT / "checkpoints/nano-v41"


def measurements(kind, version):
    key = "v4" if version == "v4" else "final"
    runs = json.loads((OUT/"test.json").read_text())[kind][key].values()
    neg = json.loads((OUT/"negation.json").read_text())[kind][key].values()
    return [mean(run[s]["accuracy"] for run in runs) for s in ("reword","transfer")] + [
        mean(run["real"]["tasks"][task] for run in runs) for task in ("banking","reviews")
    ] + [mean(run["joint"] for run in neg)]


if __name__ == "__main__":
    svg = chart(measurements, ("v4", "v4.1"), ("v4 · 936", "v4.1 · 4,692"))
    (ROOT / "docs/nano-v41.svg").write_text(svg)
