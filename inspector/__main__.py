"""Local, threaded Nano inference and inspection."""
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
import errno
from pathlib import Path
from time import perf_counter
import json

import torch
from safetensors.torch import load_file

from brizolite.nano import BASE, render
from brizolite.v2 import Variant
from brizolite.v3 import NanoV3

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FILES = {"/": HERE/"index.html", "/app.js": HERE/"app.js",
         "/style.css": HERE/"style.css", "/logo.svg": ROOT/"brand/ray/logo.svg",
         "/mark.svg": ROOT/"brand/ray/mark.svg"}
MODELS = {}
FOLDERS = {"6.6": "6.6/full", "6.6 KD": "6.6/kd", "6.6 Tasks": "6.6/tasks",
           "6.5": "6.5/semantic", "6.5 Plain": "6.5/plain", "6.5 Retain": "6.5/retain",
           "6.4": "6.4/binding", "6.4 NLL": "6.4/nll",
           "6.3 Nano": "6.3/nano", "6.3 17M": "6.3/17m", "6.3 68M": "6.3/68m",
           "6.2": "6.2/tables", "6.2 Mixed": "6.2/mixed", "6.2 Balanced": "6.2/balanced",
           "6.1": "61/logic", "6.1 Control": "61/control",
           "6": "6/composition", "6 Atomic": "6/atomic",
           "5.1 CPU": "51/cpu", "5.1 MPS": "51/mps", "5.1 Modal": "51/modal",
           "5.1 Kaggle CPU": "51/kaggle-cpu", "5.1 Kaggle GPU": "51/kaggle-gpu", "5.1 Mac": "51/mac",
           "5.1": "51/both", "5.1 Change": "51/change", "5.1 Stable": "51/stable",
           "5.1 NLL": "51/nll", "5": "5/contrast", "5 NLL": "5/nll"}


def discover():
    for version in (*FOLDERS, "4.1", "4", "3", "2", "1"):
        if version=="6.3 68M" and not (ROOT/"runs/ettin68/pytorch_model.bin").exists():
            continue
        folder = FOLDERS.get(version, version.replace(".", ""))
        for path in sorted((ROOT/"checkpoints"/f"nano-v{folder}").glob("*.safetensors")):
            kind, _, seed = path.stem.partition("-")
            MODELS[f"v{version} · {kind.title()}" + (f" · {seed}" if seed else "")] = (version, kind, path)


discover()


@lru_cache(maxsize=3)
def load(key):
    version, kind, path = MODELS[key]
    base = str(ROOT/".ettin") if (ROOT/".ettin/config.json").exists() else BASE
    if version=="6.3 68M":
        base = str(ROOT/"runs/ettin68")
    if version in ("1", "2"):
        model = Variant(kind, base)
        model.reader.load_state_dict(load_file(path))
        return model.eval()
    return NanoV3(kind, base).restore(path)


def rounded(x):
    return x.double().round(decimals=6).tolist()


@torch.inference_mode()
def inspect(data):
    key, state, question, options = (data[k] for k in ("model", "state", "question", "options"))
    if (key not in MODELS or data["type"] not in ("noul", "choice", "score")
            or not isinstance(options, list) or not 2 <= len(options) <= 8
            or not all(isinstance(s, str) and s.strip() for s in [state, question, *options])
            or len(set(options)) != len(options)):
        raise ValueError("Вкажіть текст, питання й 2–8 різних варіантів.")
    model = load(key)
    q = dict(type=data["type"], instructions=question, open_set=False,
             criteria={str(i): s for i, s in enumerate(options)})
    qs = {"q": q}
    texts = model.paths(state, qs) if model.kind == "joint" else [state, *render(q)]
    batch = model.tokenizer(texts, padding=True, return_tensors="pt")
    if batch.input_ids.shape[1] > 128:
        raise ValueError(f"{key} — найдовший блок має {batch.input_ids.shape[1]} токенів. Ліміт 128.")
    # Capture raw logits from the same public prediction used by the experiments.
    scores = []
    hook = model.reader.register_forward_hook(lambda m, args, out: scores.append(out[0]))
    try:
        start = perf_counter()
        probs = model.predict(state, qs)["q"]
        ms = (perf_counter()-start)*1000
    finally:
        hook.remove()
    result = dict(kind=model.kind, temperature=model.temperature(q), probs=list(probs.values()), logits=rounded(scores[0]),
                  ms=round(ms, 2), texts=texts)
    if data.get("quick"):
        return result
    out = model.encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                        output_attentions=True, output_hidden_states=True)
    paths = []
    for i, length in enumerate(batch.attention_mask.sum(1).tolist()):
        ids = batch.input_ids[i, :length].tolist()
        # Last hidden state includes final layer norm, unlike the last block output.
        layers = [h[i,:length] for h in out.hidden_states] + [out.last_hidden_state[i,:length]]
        paths.append(dict(ids=ids, tokens=model.tokenizer.convert_ids_to_tokens(ids),
                          vectors=rounded(torch.stack(layers)),
                          attention=rounded(torch.stack([a[i,:,:length,:length] for a in out.attentions]))))
    if model.kind == "reader":
        head = model.reader
        h = out.last_hidden_state
        opts = torch.stack([x[:n].mean(0) for x,n in zip(h[1:],batch.attention_mask.sum(1)[1:])])
        queries = head.query(opts).reshape(1,2*len(opts),-1)
        kv = torch.cat([h[:1,:len(paths[0]["ids"])],head.empty],1)
        _, weights = head.attend(queries,kv,kv,average_attn_weights=False)
        result["cross"] = rounded(weights[0])
    return dict(result, paths=paths)


# Shared PyTorch modules use temporary hooks during prediction.
prediction_lock = Lock()


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def send(self, body, mime="application/json", status=200):
        if mime == "application/json":
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/models":
            with prediction_lock:
                discover()
                keys = list(MODELS)
            return self.send(keys)
        if self.path not in FILES:
            return self.send_error(404)
        path = FILES[self.path]
        self.send(path.read_bytes(), {".html":"text/html",".css":"text/css",
                                      ".js":"text/javascript",".svg":"image/svg+xml"}[path.suffix])

    def do_POST(self):
        if self.path != "/inspect" or self.headers.get_content_type() != "application/json":
            return self.send_error(400)
        try:
            n = int(self.headers.get("Content-Length",0))
            if not 0 < n <= 16384:
                raise ValueError("Завеликий запит")
            data = json.loads(self.rfile.read(n))
            with prediction_lock:
                result = inspect(data)
        except (ValueError, KeyError, TypeError) as err:
            return self.send({"error": str(err)}, status=400)
        self.send(result)


if __name__ == "__main__":
    torch.set_num_threads(4)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        raise SystemExit("Порт 8765 зайнятий. Якщо Inspector уже запущено, відкрийте http://127.0.0.1:8765/") from None
    print("Nano Inspector → http://127.0.0.1:8765", flush=True)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
