"""Generate the README graphic from the two saved evaluation reports."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def chart():
    runs = [json.loads((ROOT / f"checkpoints/nano-v{v}/test.json").read_text()) for v in (2, 3)]
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 454">
<title>Accuracy on held-out examples, three seeds per version</title>
<rect width="960" height="454" rx="18" fill="#060518"/>
<g fill="#f4f4f6" font-family="Helvetica,Arial,sans-serif">
<text x="34" y="46" font-size="24">Accuracy by evaluation set</text>
<g font-size="16"><circle cx="640" cy="40" r="6" fill="#ac93ff"/>
<text x="655" y="46">v2 frozen</text>
<circle cx="780" cy="40" r="6" fill="#ccff21"/>
<text x="795" y="46">v3 tuned</text></g>
<path stroke="#302a48" d="M34 70H926M34 188H926M34 306H926"/>
''']
    for i, (split, label) in enumerate([("control", "Familiar wording"),
                                        ("reword", "New wording"),
                                        ("transfer", "New tasks")]):
        y = 113 + 118*i
        svg.append(f'<text x="34" y="{y+22}" font-size="21">{label}</text>')
        for kind in ("reader","joint"):
            svg.append(f'<text x="249" y="{y+5}" font-size="16" fill="#c6c1df">{kind.title()}</text>')
            for version, color in zip(runs, ["#ac93ff","#ccff21"]):
                pct = mean(s[split]["accuracy"] for s in version[kind].values())*100
                svg.append(f'<rect x="320" y="{y-11}" width="{pct*5:.2f}" height="8" rx="4" fill="{color}"/>')
                svg.append(f'<text x="925" y="{y-2}" font-size="16" text-anchor="end" fill="{color}">{pct:.1f}%</text>')
                y += 16
            y += 17
    return '\n'.join(svg+['</g></svg>\n'])


if __name__ == "__main__":
    (ROOT / "docs/nano-v3.svg").write_text(chart())
