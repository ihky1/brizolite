"""Partial fine-tuning of Ettin. Cache the input to block six, never its output."""
import math
from safetensors import safe_open
import torch
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import load_file

from .nano import BASE, render
from .v2 import Variant


class NanoV3(Variant):
    def __init__(self, kind, path=BASE):
        if kind not in ("reader", "joint"):
            raise ValueError(kind)
        super().__init__(kind, path)
        self.encoder.layers[-2:].requires_grad_(True)
        self.encoder.final_norm.requires_grad_(True)

    def tuning_state(self):
        return {k: v.detach() for k, v in self.named_parameters() if v.requires_grad}

    def restore(self, path):
        with safe_open(path,framework="pt") as f:
            temperature = float((f.metadata() or {}).get("yes_no_temperature",1))
        if not math.isfinite(temperature) or temperature<=0:
            raise ValueError("Invalid yes/no temperature")
        weights = load_file(path)
        if weights.keys() != self.tuning_state().keys():
            raise ValueError("Expected matched head, final norm and two upper layers")
        self.load_state_dict(weights, strict=False)
        self.yes_no_temperature = temperature
        return self.eval()

    @torch.no_grad()
    def prepare(self, rows):
        groups = []
        for r in rows:
            if self.kind == "joint":
                texts = self.paths(r["state"], r["questions"])
            else:
                q, = r["questions"].values()
                texts = [r["state"], *render(q)]
            groups.append(texts)
        texts = list(dict.fromkeys(t for g in groups for t in g))
        bank = {}
        for start in range(0, len(texts), 64):
            block = texts[start:start+64]
            batch = self.tokenizer(block, padding=True, return_tensors="pt")
            if batch.input_ids.shape[1] > 128:
                raise ValueError("pilot limit exceeded")
            masks = batch.attention_mask
            batch = batch.to(next(self.encoder.parameters()).device)
            hidden = self.encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                                  output_hidden_states=True).hidden_states[-3]
            for t, h, mask in zip(block, hidden, masks):
                bank[t] = h[mask.bool()] if h.device.type == "cpu" else h.index_select(
                    0, mask.nonzero().flatten().to(h.device))
        return [(r, [bank[t] for t in g]) for r, g in zip(rows, groups)]

    def forward(self, groups):
        # Repeated definitions share the upper pass within a single optimizer step.
        unique = list(dict.fromkeys(t for g in groups for t in g))
        index = {x:i for i,x in enumerate(unique)}
        x = pad_sequence(unique, batch_first=True)
        pos = torch.arange(x.size(1), device=x.device)[None]
        valid = pos < torch.tensor([len(t) for t in unique], device=x.device)[:, None]
        full, local = self.encoder._update_attention_mask(valid.long(), output_attentions=False)
        for layer in self.encoder.layers[-2:]:
            x = layer(x, attention_mask=full, sliding_window_mask=local, position_ids=pos)[0]
        x = self.encoder.final_norm(x)
        pooled = (x * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        memory = mask = None
        if self.kind == "reader":
            states = [index[g[0]] for g in groups]
            memory, mask = x[states], valid[states]
            groups = [g[1:] for g in groups]
        else:
            pooled = torch.cat([x[:, 0], pooled], -1)
        width = max(map(len, groups))
        ids = torch.tensor([[index[t] for t in g] + [0]*(width-len(g)) for g in groups], device=x.device)
        return self.reader(memory, mask, pooled[ids])
