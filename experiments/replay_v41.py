"""Small repeatability probe for CPU backpropagation, independent of the test set."""
import argparse
from copy import deepcopy
from random import Random

import torch

from brizolite.nano import BASE
from brizolite.schedule_v41 import stages
from brizolite.v3 import NanoV3
from experiments.v2 import HEADS
from experiments.v3 import epoch
from experiments.v4 import read, schedule


def compare(model, data):
    def train_copy():
        copy = deepcopy(model)
        torch.manual_seed(17)
        opt = torch.optim.AdamW([
            dict(params=copy.reader.parameters(), lr=.001),
            dict(params=[v for v in copy.encoder.parameters() if v.requires_grad], lr=2e-5)
        ])
        epoch(copy, data, opt)
        return copy.tuning_state()

    a, b = train_copy(), train_copy()
    return max((a[k]-b[k]).abs().max().item() for k in a)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    args = parser.parse_args()
    original = list(schedule(50000))
    assert original == list(stages())[:2]
    rows = read("train")
    ids = list(range(4096))
    Random("0/0/17").shuffle(ids)
    for kind in ("reader", "joint"):
        torch.set_num_threads(4)
        model = NanoV3(kind, args.base)
        torch.manual_seed(17)
        model.reader = HEADS[kind](model.encoder.config.hidden_size)
        cache = model.prepare([rows[i] for i in original[0][:4096]])
        data = [cache[i] for i in ids[:512]]
        for threads in (4,1):
            torch.set_num_threads(threads)
            print(kind, threads, compare(model, data))


if __name__ == "__main__":
    main()
