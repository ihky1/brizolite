"""Offline teacher pilot for pinned Qwen3 or OLMo3 snapshots. No downloads or training."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import torch

REVISIONS = {
    "Qwen/Qwen3-4B-Instruct-2507":"cdbee75f17c01a7cc42f958dc650907174af0554",
    "allenai/Olmo-3-7B-Instruct":"6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
}


def prompts(rule):
    for rank in range(1,5):
        for yes,no in (("A","B"),("B","A")):
            yield ("For four places numbered 1 to 4, decide if place "
                   f"{rank} satisfies the rule. Rule: {json.dumps(rule)}. "
                   f"Answer with one letter only. {yes} = yes. {no} = no.")


def reduce_scores(logits):
    """Align the swapped label order and report position sensitivity."""
    if logits.shape!=(8,2) or not torch.isfinite(logits).all():
        raise ValueError("Expected eight finite pairs of logits")
    scores = logits.float().softmax(-1).reshape(4,2,2)
    a,b = scores[:,0,0],scores[:,1,1]
    return (a+b)/2,(a-b).abs()


def record(q,p,logits):
    from experiments.ray91_data import evaluate
    prob,gap = reduce_scores(logits)
    mask = sum(1<<i for i,v in enumerate(prob) if v>=.5)
    exact = mask==evaluate(p)
    return dict(id=sha256(q.encode()).hexdigest(),prob=prob.tolist(),gap=gap.tolist(),
                correct=exact,keep=bool(exact and gap.max()<=.15))


@torch.inference_mode()
def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from experiments.ray96_data import generate
    parser = argparse.ArgumentParser()
    parser.add_argument("teacher",choices=REVISIONS)
    parser.add_argument("--limit",type=int,default=128,choices=range(1,513),metavar="1..512")
    args = parser.parse_args()
    settings = dict(revision=REVISIONS[args.teacher],local_files_only=True,trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(args.teacher,padding_side="left",**settings)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    labels = [tok.encode(c,add_special_tokens=False) for c in ("A","B")]
    if any(len(x)!=1 for x in labels) or labels[0]==labels[1]:
        raise ValueError("Label tokenizer mismatch")
    model = AutoModelForCausalLM.from_pretrained(args.teacher,use_safetensors=True,
                                                torch_dtype="auto",**settings).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    rows = generate()[64000:]
    root = Path("runs/ray96")
    root.mkdir(exist_ok=True,parents=True)
    path = root/(args.teacher.split("/")[-1]+".jsonl")
    with path.open("x") as f:
        for q,p in rows[:args.limit]:
            batch = [tok.apply_chat_template([dict(role="user",content=text)],
                     tokenize=False,add_generation_prompt=True) for text in prompts(q)]
            x = tok(batch,return_tensors="pt",padding=True,add_special_tokens=False).to(device)
            logits = model(**x,use_cache=False).logits[:,-1,[l[0] for l in labels]]
            item = record(q,p,logits)
            item.update(teacher=args.teacher,revision=settings["revision"])
            f.write(json.dumps(item)+"\n")


if __name__=="__main__":
    main()
