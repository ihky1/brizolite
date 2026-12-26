"""Public NLI checkpoints, zero-shot forced choice on the same held-out worlds."""
import json
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from brizolite.logic61 import generate, OPS
from statistics import mean

MODELS = {
    "typeform/distilbert-base-uncased-mnli": "cfa538a0fddbbd978fefe8966c1aeff7ad409c90",
    "cross-encoder/nli-MiniLM2-L6-H768": "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",
}


def summarize(rows, choices):
    hits = [p==(r["gold"]["logic"]=="true") for r,p in zip(rows,choices,strict=True)]
    # Four truth assignments for the same query and distractors form a table.
    tables = [all(hits[i+j:i+32:8]) for i in range(0,len(rows),32) for j in range(8)]
    return dict(tables=mean(tables),complete_tables={op:mean(tables[i::8]) for i,op in enumerate(OPS)},
                accuracy=mean(hits), complete=mean(all(hits[i:i+8]) for i in range(0,len(hits),8)),
                ops={op:mean(hits[i::8]) for i,op in enumerate(OPS)},
                domains={topic:mean(h for r,h in zip(rows,hits) if r["domain"]==topic)
                         for topic in sorted(set(r["domain"] for r in rows))})


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    output = Path("runs/nli61.json")
    results = {}
    for model,rev in MODELS.items():
        tok = AutoTokenizer.from_pretrained(model,revision=rev,token=False)
        net = AutoModelForSequenceClassification.from_pretrained(model,revision=rev,
                        use_safetensors=True,token=False).eval()
        labels = {label.lower():key for key,label in net.config.id2label.items()}
        print(model,labels,flush=True)
        result = dict(revision=rev,parameters=sum(p.numel() for p in net.parameters()),labels=labels)
        for split in ("transfer","alternate"):
            rows = list(generate(split))
            choices = []
            for i in range(0,len(rows),32):
                batch = rows[i:i+32]
                claims = [r["questions"]["logic"]["instructions"].removeprefix("Is this true? ") for r in batch]
                inputs = tok([r["state"] for r in batch],claims,padding=True,return_tensors="pt")
                scores = net(**inputs).logits
                choices.extend((scores[:,labels["entailment"]]>scores[:,labels["contradiction"]]).tolist())
            result[split] = summarize(rows,choices)
            print(split,result[split],flush=True)
        results[model] = result
        output.write_text(json.dumps(results,indent=2)+"\n")
        del net


if __name__=="__main__":
    main()
