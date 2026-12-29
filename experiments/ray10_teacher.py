"""Pinned Qwen3-8B soft targets on SNLI and BoolQ training rows only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
from random import Random
from time import perf_counter
import torch

MODEL = 'Qwen/Qwen3-8B'
REV = 'b968826d9c46dd6066d109eabc6255188de91218'
SHARDS = ('31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f', '5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282', 'c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836', 'b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a', '20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff')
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
             "generation_config.json",*(f"model-{i:05d}-of-00005.safetensors" for i in range(1,6))]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get,files))


@torch.inference_mode()
def teach(data,tok):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    root = Path('qwen')
    fetch(root)
    t = AutoTokenizer.from_pretrained(root,padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(root,dtype=torch.bfloat16).cuda().eval()
    ids = [t.encode(s,add_special_tokens=False) for s in ('Yes','No')]
    assert all(len(x)==1 for x in ids)
    indices = Random(10).sample(range(1040000,1280000),8192)
    soft = {}
    for i in range(0,len(indices),32):
        keys = indices[i:i+32]
        prompts = []
        for k in keys:
            row = data[k,:112].tolist()
            sep = row.index(tok.sep_token_id)
            q,d = tok.decode(row[1:sep]),tok.decode(row[sep+1:],skip_special_tokens=True)
            task = 'Is the hypothesis entailed?' if k<1240000 else 'Answer the question.'
            text = f'{task} Answer Yes or No only.\nText: {d}\nQuery: {q}'
            prompts.append(t.apply_chat_template([dict(role='user',content=text)],tokenize=False,
                            add_generation_prompt=True,enable_thinking=False))
        x = t(prompts,padding=True,return_tensors='pt').to('cuda')
        scores = model(**x,use_cache=False,logits_to_keep=1).logits[:,-1,[l[0] for l in ids]]
        soft.update(zip(keys,scores.float().softmax(1)[:,0].tolist()))
    return soft
