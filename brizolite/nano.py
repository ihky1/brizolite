"""Frozen Ettin token memory and trainable two-query option reader."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from .data import labels

BASE = "jhu-clsp/ettin-encoder-17m"
REV = "987607455c61e7a5bbc85f7758e0512ea6d0ae4c"


class Reader(nn.Module):
    def __init__(self, d, width=128):
        super().__init__()
        self.query = nn.Linear(d, 2*width)
        self.empty = nn.Parameter(torch.zeros(1, 1, d))
        self.attend = nn.MultiheadAttention(width, 4, kdim=d, vdim=d, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.roles = nn.ModuleList(nn.Sequential(nn.Linear(width, 64), nn.GELU(),
                                                 nn.Linear(64, 1)) for _ in range(2))

    def forward(self, memory, mask, schemas):
        b, k, _ = schemas.shape
        queries = self.query(schemas).reshape(b, k*2, -1)
        kv = torch.cat([memory, self.empty.expand(b, -1, -1)], dim=1)
        read, _ = self.attend(queries, kv, kv, key_padding_mask=F.pad(~mask, (0, 1)),
                              need_weights=False)
        h = self.norm(queries + read).reshape(b, k, 2, -1)
        pos, neg = [layer(h[:, :, i]).squeeze(-1) for i, layer in enumerate(self.roles)]
        return pos - neg


def render(q):
    return [f"{q['type']} | {q['instructions']} | {q.get('values', {}).get(k, '')} {v}"
            for k, v in q["criteria"].items()]


def distribution(scores, q):
    logp = scores.log_softmax(0)
    if q["open_set"]:
        peak = scores.max()
        logp = torch.cat([logp + F.logsigmoid(peak), F.logsigmoid(-peak).view(1)])
    return logp


class Nano(nn.Module):
    def __init__(self, path=BASE):
        super().__init__()
        opts = dict(revision=REV) if path == BASE else {}
        self.tokenizer = AutoTokenizer.from_pretrained(path, **opts)
        self.encoder = AutoModel.from_pretrained(path, attn_implementation="eager",
                                                 reference_compile=False, **opts)
        self.encoder.requires_grad_(False).eval()
        self.reader = Reader(self.encoder.config.hidden_size)

    @torch.no_grad()
    def encode(self, texts):
        batch = self.tokenizer(texts, padding=True, return_tensors="pt")
        if batch.input_ids.shape[1] > 128:
            raise ValueError("pilot limit: 128 tokens per block")
        batch = batch.to(next(self.reader.parameters()).device)
        h = self.encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask).last_hidden_state
        return [v[m.bool()] for v, m in zip(h, batch.attention_mask)]

    @torch.no_grad()
    def predict(self, state, questions):
        self.eval()
        descriptions = [s for q in questions.values() for s in render(q)]
        memory, *options = self.encode([state, *descriptions])
        schemas = torch.stack([x.mean(0) for x in options])
        mask = torch.ones(1, len(memory), dtype=torch.bool, device=memory.device)
        scores = self.reader(memory[None], mask, schemas[None])[0]
        result = {}
        for key, q in questions.items():
            n = len(q["criteria"])
            p = distribution(scores[:n], q).exp().tolist()
            result[key] = dict(zip(labels(q), p))
            scores = scores[n:]
        return result
