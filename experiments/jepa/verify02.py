"""Re-evaluate downloaded heads locally without training or action labels as inputs."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn.functional import normalize

from brizolite.nano import Nano
from .orders import WORDS, phrases, states
from .order_model import OrderPredictor, embed, prototypes
from .train02 import pairs, evaluate


@torch.no_grad()
def main():
    root = Path("checkpoints/jepa-v0.2")
    torch.set_num_threads(4)
    encoder = Nano(".ettin").eval()
    bank = prototypes(encoder)
    actions = embed(encoder, [s for op in WORDS for s in phrases(op)]).view(len(WORDS), 94, -1)
    test = pairs(states()[1], "cpu")
    report = []
    for path in sorted(root.glob("orders-*.safetensors")):
        _, n, seed = path.stem.split("-")
        weights = load_file(path)
        commands = normalize(actions - weights.pop("center"), dim=-1)
        model = OrderPredictor().eval()
        model.load_state_dict(weights)
        result = evaluate(model, bank, test, commands)
        report.append(dict(variants=int(n), seed=int(seed), **result))
        print(path.name, *(round(result[s]["changed"]*100, 2)
                           for s in ("known", "paraphrase", "followup")))
    Path("runs/verified02.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
