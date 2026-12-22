"""Small labelled matrix built from all three treatment arms."""
from pathlib import Path
import json
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checkpoints/nano-v5"


def chart():
    runs = json.loads((OUT/"test.json").read_text())
    neg = json.loads((OUT/"negation.json").read_text())
    lines = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 475">
<title>Accuracy by architecture and training objective. Average across three seeds.</title>
<rect width="980" height="475" rx="18" fill="#060518"/>
<g fill="#f4f4f6" font-family="Helvetica,Arial,sans-serif">
<text x="30" y="52" font-size="24">Accuracy · 3 seeds</text>
<text x="446" y="51" font-size="22" text-anchor="middle">Reader</text>
<text x="790" y="51" font-size="22" text-anchor="middle">Joint</text>
<path stroke="#302a48" d="M618 28V447"/>''']
    names = ["Negation · all four", "Unseen topics · all four", "New tasks",
             "New wording", "Banking · 2 options", "Reviews"]
    for i, name in enumerate(names):
        y = 149 + i*55
        lines.append(f'<path stroke="#302a48" d="M30 {y-34}H950"/>')
        lines.append(f'<text x="30" y="{y}" font-size="19">{name}</text>')
    for offset, kind in enumerate(("reader","joint")):
        for i, (arm, label) in enumerate([("v41","v4.1"), ("nll","NLL"), ("contrast","v5")]):
            x = 340 + offset*344 + i*106
            color = ["#b3b0cf","#b29bff","#ccff21"][i]
            lines.append(f'<g font-size="19" text-anchor="middle" fill="{color}">')
            lines.append(f'<text x="{x}" y="90">{label}</text>')
            data = runs[kind][arm].values()
            values = [mean(p["joint"] for p in neg[kind][arm].values()),
                      mean(p["unseen"]["edits"]["joint"] for p in data),
                      *[mean(p[s]["accuracy"] for p in data) for s in ("transfer","reword")],
                      *[mean(p["real"]["tasks"][k] for p in data) for k in ("banking","reviews")]]
            for j, value in enumerate(values):
                lines.append(f'<text x="{x}" y="{149+55*j}">{value:.1%}</text>')
            lines.append("</g>")
    return "\n".join(lines+["</g></svg>\n"])


if __name__ == "__main__":
    (ROOT/"docs/nano-v5.svg").write_text(chart())
