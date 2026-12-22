"""Generate a comparison figure from the actual matched runs."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checkpoints/nano-v4"


def measurements(kind, version):
    current = json.loads((OUT/"test.json").read_text())[kind].values()
    previous = json.loads((ROOT/"checkpoints/nano-v3/test.json").read_text())[kind].values()
    neg = json.loads((OUT/"negation.json").read_text())[kind][version].values()
    runs = current if version=="v4" else previous
    field = "real" if version=="v4" else "real_v3"
    return [mean(run[s]["accuracy"] for run in runs) for s in ("reword","transfer")] + [
        mean(run[field]["tasks"][task] for run in current) for task in ("banking","reviews")
    ] + [mean(run["joint"] for run in neg)]


def chart(measure=measurements, versions=("v3","v4"), captions=("v3 / 9,960","v4 / 50,000")):
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 516">
<title>Reader and Joint, Nano v3 versus Nano v4</title>
<rect width="960" height="516" rx="18" fill="#060518"/>
<g fill="#f4f4f6" font-family="Helvetica,Arial,sans-serif">
<text x="34" y="46" font-size="24">Accuracy · three seeds</text>
<text x="685" y="46" font-size="18" fill="#ac93ff">v3 / 9,960</text>
<text x="812" y="46" font-size="18" fill="#ccff21">v4 / 50,000</text>
<text x="249" y="94" font-size="19">Reader</text>
<text x="606" y="94" font-size="19">Joint</text>''']
    for i, label in enumerate(["New wording", "Unseen tasks", "Banking · 2 options",
                               "Reviews", "Negation · all four"]):
        y = 145 + i*76
        parts.append(f'<path stroke="#302a48" d="M34 {y-34}H926"/>')
        parts.append(f'<text x="34" y="{y+10}" font-size="19">{label}</text>')
    for x,kind in [(249,"reader"),(606,"joint")]:
        for offset,version,color in [(0,versions[0],"#ac93ff"),(23,versions[1],"#ccff21")]:
            for i, value in enumerate(measure(kind,version)):
                y = 145+i*76+offset
                parts.append(f'<rect x="{x}" y="{y-11}" width="{value*242:.2f}" height="9" rx="4" fill="{color}"/>')
                parts.append(f'<text x="{x+315}" y="{y-1}" font-size="16" text-anchor="end" fill="{color}">{value:.1%}</text>')
    svg = '\n'.join(parts+["</g></svg>\n"])
    return svg.replace('v3 / 9,960', captions[0]).replace('v4 / 50,000', captions[1]).replace(
        'Nano v3 versus Nano v4', f'Nano {versions[0]} versus Nano {versions[1]}')


if __name__=="__main__":
    (ROOT/"docs/nano-v4.svg").write_text(chart())
