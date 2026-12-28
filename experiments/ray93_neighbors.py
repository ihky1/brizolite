"""Frozen encoders, no updates. Nearest example in a shared reference bank."""
from pathlib import Path
import sys
import json

MODELS = {
    "L3":("sentence-transformers/paraphrase-MiniLM-L3-v2","4ca70771034acceecb2e72475f72050fcdde4ddc"),
    "L6":("sentence-transformers/all-MiniLM-L6-v2","1110a243fdf4706b3f48f1d95db1a4f5529b4d41")}
ROOT = Path("runs/ray93")


def download():
    import requests
    for name,(repo,rev) in MODELS.items():
        path = ROOT/name
        path.mkdir(parents=True,exist_ok=True)
        for file in ("config.json","tokenizer.json","tokenizer_config.json","vocab.txt","model.safetensors"):
            if (path/file).exists():
                continue
            r = requests.get(f"https://huggingface.co/{repo}/resolve/{rev}/{file}",timeout=90)
            r.raise_for_status()
            (path/file).write_bytes(r.content)
            print(name,file,len(r.content))


if __name__=="__main__" and "--download" in sys.argv:
    download()
    sys.exit()

import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer
from experiments.ray93_eval import audit, generate, evaluate, OUT, PRIMARY
from random import Random


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    tests = audit()
    bank = Random(93).sample(list(dict((q,evaluate(p)) for q,p in generate()).items()),4096)
    report = {}
    for name in ("L3","L6","Ettin"):
        path = ROOT/name if name!="Ettin" else Path(".ettin")
        model = AutoModel.from_pretrained(path,local_files_only=True).eval()
        tok = AutoTokenizer.from_pretrained(path,local_files_only=True)

        def encode(texts):
            vectors = []
            for i in range(0,len(texts),64):
                x = tok(texts[i:i+64],padding=True,return_tensors="pt",return_token_type_ids=False)
                h = model(**x).last_hidden_state
                vectors.append(normalize((h*x.attention_mask[:,:,None]).sum(1)))
            return torch.cat(vectors)

        embeddings = encode([q for q,m in bank])
        r = report[name] = dict(params=sum(p.numel() for p in model.parameters()))
        for key,rows in tests.items():
            idx = (encode([q for q,p in rows])@embeddings.T).argmax(1)
            pred = [bank[i][1] for i in idx]
            ok = torch.tensor([m==evaluate(p) for m,(_,p) in zip(pred,rows)])
            r[key] = dict(exact=ok.float().mean().item(),paired=ok.view(-1,2).all(1).float().mean().item(),masks=pred)
        r["transfer"] = {m:sum(r[k][m] for k in PRIMARY)/3 for m in ("exact","paired")}
        print(name,r["params"],r["transfer"])
    (OUT/"neighbors.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    run()
