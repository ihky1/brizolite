"""One fixed synthetic train cache. Qwen never sees test items or SCONE."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
from random import Random
from time import perf_counter
import torch

from experiments.ray96_teacher import REVISIONS, prompts, record

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REV = REVISIONS[MODEL]
SHARDS = ("75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
          "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
          "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d")


def fetch(root):
    import requests
    root.mkdir(exist_ok=True)
    def get(name):
        h = sha256()
        url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}"
        with requests.get(url,stream=True,timeout=(30,180)) as r:
            r.raise_for_status()
            with (root/name).open("wb") as f:
                for block in r.iter_content(4*1024**2):
                    h.update(block)
                    f.write(block)
        if name.endswith(".safetensors") and h.hexdigest()!=SHARDS[int(name[6:11])-1]:
            raise ValueError("Invalid Qwen weights")
    files = ["config.json","model.safetensors.index.json","tokenizer.json","tokenizer_config.json",
             "generation_config.json",*(f"model-{i:05d}-of-00003.safetensors" for i in range(1,4))]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get,files))


def select(rows):
    rng = Random(97)
    selected = {}
    for start,end in ((0,64000),(64000,80000)):
        bank = {}
        for i in range(start,end):
            q,p = rows[i]
            if i>=64000 or i%40>=4:
                bank[q] = p
        for q in rng.sample(sorted(bank.keys()-selected.keys()),2048):
            selected[q] = bank[q]
    return list(selected.items())


@torch.inference_mode()
def teach(rows,out):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    root = Path("qwen")
    start = perf_counter()
    fetch(root)
    tok = AutoTokenizer.from_pretrained(root,padding_side="left",local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    labels = [tok.encode(c,add_special_tokens=False) for c in ("A","B")]
    assert all(len(v)==1 for v in labels) and labels[0]!=labels[1]
    model = AutoModelForCausalLM.from_pretrained(root,local_files_only=True,use_safetensors=True,
                dtype=torch.bfloat16,attn_implementation="sdpa").eval().cuda()
    ready = perf_counter()
    print("Teacher loaded",ready-start,flush=True)
    tasks = select(rows)
    records = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(0,len(tasks),16):
        batch = [tok.apply_chat_template([dict(role="user",content=text)],tokenize=False,
                 add_generation_prompt=True) for q,p in tasks[i:i+16] for text in prompts(q)]
        x = tok(batch,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
        logits = model(**x,use_cache=False,logits_to_keep=1).logits[:,-1,[l[0] for l in labels]]
        for (q,p),pair in zip(tasks[i:i+16],logits.float().cpu().reshape(-1,8,2),strict=True):
            records.append(record(q,p,pair))
        if i%1024==0:
            print("Qwen",i+16,flush=True)
    stats = dict(model=MODEL,revision=REV,load_seconds=ready-start,seconds=perf_counter()-ready,
                 peak=torch.cuda.max_memory_allocated(),n=len(records),correct=sum(r["correct"] for r in records),
                 keep=sum(r["keep"] for r in records),records=records)
    if not stats["keep"]:
        raise ValueError("No verified teacher examples")
    (out/"teacher.json").write_text(json.dumps(stats))
    print("Accepted",stats["keep"],flush=True)
