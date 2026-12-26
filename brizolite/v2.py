"""Two frozen-Ettin references with the same per-option API as Nano."""
import torch
from torch import nn

from .nano import BASE, Nano, distribution, render
from .data import labels


class Pooled(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.LayerNorm(4*d), nn.Linear(4*d, 176),
                                   nn.GELU(), nn.Linear(176, 1))

    def forward(self, memory, mask, schemas):
        state = (memory * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        s = state[:, None].expand_as(schemas)
        return self.score(torch.cat([s, schemas, s*schemas, (s-schemas).abs()], -1)).squeeze(-1)


class Joint(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.LayerNorm(2*d), nn.Linear(2*d, 352),
                                   nn.GELU(), nn.Linear(352, 1))

    def forward(self, memory, mask, schemas):
        # Each candidate already includes the state via bidirectional attention.
        return self.score(schemas).squeeze(-1)


class Variant(Nano):
    def __init__(self, kind, path=BASE):
        super().__init__(path)
        self.kind = kind
        if kind != "reader":
            self.reader = {"joint": Joint, "pooled": Pooled}[kind](self.encoder.config.hidden_size)

    def temperature(self,q):
        if not q["open_set"] and len(q["criteria"])==2 and set(q["criteria"].values())=={"Yes","No"}:
            return getattr(self,"yes_no_temperature",1.)
        return 1.

    def paths(self, state, questions):
        return [state + self.tokenizer.sep_token + s for q in questions.values() for s in render(q)]

    @torch.no_grad()
    def predict(self, state, questions):
        if self.kind != "joint":
            return super().predict(state, questions)
        self.eval()
        paths = self.encode(self.paths(state, questions))
        scores = self.reader(None, None, joint_features(paths)[None])[0]
        result = {}
        for key, q in questions.items():
            n = len(q["criteria"])
            result[key] = dict(zip(labels(q), distribution(scores[:n]/self.temperature(q), q).exp().tolist()))
            scores = scores[n:]
        return result


def joint_features(paths):
    return torch.stack([torch.cat([x[0], x.mean(0)]) for x in paths])


def prepare_joint(model, rows):
    data = []
    for i in range(0, len(rows), 32):
        batch = rows[i:i+32]
        paths = [model.paths(r["state"], r["questions"]) for r in batch]
        vectors = model.encode([s for group in paths for s in group])
        offset = 0
        for row, group in zip(batch, paths):
            end = offset + len(group)
            data.append((row, torch.zeros(1, 1), joint_features(vectors[offset:end])))
            offset = end
    return data
