"""One-step prediction without passing the action ID or simulator to the model."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn.functional import normalize

from brizolite.nano import Nano
from .order_model import OrderPredictor, decode, embed, indices, lookup, prototypes
from .orders import FIELDS, STAGES, VALUES

STAGE_NAMES = ("new", "paid", "packed", "shipped", "delivered", "returning", "returned",
               "refunded", "void", "cancelled", "reimbursed")


@torch.no_grad()
def predict(state, command, checkpoint):
    encoder = Nano(".ettin").eval()
    bank = prototypes(encoder)
    weights = load_file(checkpoint)
    action = normalize(embed(encoder, [command]) - weights.pop("center"))
    model = OrderPredictor().eval()
    model.load_state_dict(weights)
    output = model(lookup(bank, indices([state], "cpu")), action)
    return tuple(values[i] for values, i in zip(VALUES, decode(bank, output)[0].tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command")
    parser.add_argument("--stage", choices=STAGE_NAMES, default="paid")
    parser.add_argument("--variants", type=int, choices=(2, 6, 18, 90), default=90)
    parser.add_argument("--seed", type=int, choices=(17, 29, 43), default=17)
    for field, values in zip(FIELDS[4:], VALUES[4:]):
        parser.add_argument("--"+field, choices=values, default=values[0])
    args = parser.parse_args()
    if not args.command.strip():
        parser.error("Provide a non-empty English action.")
    before = STAGES[STAGE_NAMES.index(args.stage)] + tuple(getattr(args, f) for f in FIELDS[4:])
    path = Path("checkpoints/jepa-v0.2") / f"orders-{args.variants}-{args.seed}.safetensors"
    after = predict(before, args.command, path)
    for field, old, new in zip(FIELDS, before, after):
        print(f"{field:10} {old}" + (f" → {new}" if old != new else ""))
    if after[:4] not in STAGES:
        print("Warning: inconsistent predicted order status.")


if __name__ == "__main__":
    main()
