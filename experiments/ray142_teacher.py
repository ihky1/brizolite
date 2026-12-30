"""Pinned Qwen3-4B teaching with reversed-order probability averaging."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
from random import Random
from time import perf_counter
import torch

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REV = 'cdbee75f17c01a7cc42f958dc650907174af0554'
SHARDS = ("75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
          "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
          "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d")


def fetch(root):
    import requests
    root.mkdir(exist_ok=True)
    def get(name):
        h = sha256()
        url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}"
        # Resume interrupted transfers inside the same process, before any training.
        import time
        offset = 0
        for connection in range(5):
            try:
                headers = {'Range':f'bytes={offset}-'} if offset else {}
                with requests.get(url,headers=headers,stream=True,timeout=(20,90)) as r:
                    r.raise_for_status()
                    if r.status_code==206:
                        if not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                            raise ValueError('Unexpected offset')
                    else:
                        offset,h = 0,sha256()
                    with (root/name).open('ab' if offset else 'wb') as f:
                        for block in r.iter_content(4*1024**2):
                            h.update(block)
                            offset += f.write(block)
                break
            except requests.RequestException:
                if connection==4:
                    raise
                time.sleep(2**connection)
        print('Downloaded',name,offset,flush=True)
        if name.endswith(".safetensors") and h.hexdigest()!=SHARDS[int(name[6:11])-1]:
            raise ValueError("Invalid Qwen weights")
    files = ["config.json","model.safetensors.index.json","tokenizer.json","tokenizer_config.json",
             "generation_config.json",*(f"model-{i:05d}-of-00003.safetensors" for i in range(1,4))]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get,files))


def prompt(d,q,opts):
    choices = '\n'.join(f'{chr(65+i)}. {opt}' for i,opt in enumerate(opts))
    return f'Context: {d}\n{q}\n{choices}\nAnswer with the letter of the best option only.'


@torch.no_grad()
def teach(rows,out):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    start = perf_counter()
    root = Path('teacher')
    fetch(root)
    tok = AutoTokenizer.from_pretrained(root,padding_side='left',local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(root,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    labels = [tok.encode(c,add_special_tokens=False) for c in 'ABCDEF']
    assert all(len(t)==1 for t in labels)
    ready = perf_counter()
    print('Teacher ready',ready-start,flush=True)
    texts = [tok.apply_chat_template([dict(role='user',content=prompt(d,q,order))],
        tokenize=False,add_generation_prompt=True) for d,q,opts in rows for order in (opts,opts[::-1])]
    ids = tok(texts,add_special_tokens=False,return_attention_mask=False).input_ids
    indices = sorted(range(len(ids)),key=lambda i:len(ids[i]))
    logits = torch.empty(len(ids),6,device='cuda')
    for start_idx in range(0,len(ids),48):
        ix = indices[start_idx:start_idx+48]
        batch = tok.pad([{'input_ids':ids[i]} for i in ix],padding=True,
                        return_attention_mask=True,return_tensors='pt').to('cuda')
        scores = model(**batch,use_cache=False,logits_to_keep=1).logits
        logits[ix] = scores[:,-1,[l[0] for l in labels]].float()
    probs,gaps = [],[]
    for (_,_,opts),pair in zip(rows,logits.cpu().view(-1,2,6),strict=True):
        a,b = (pair[:,:len(opts)]/1.5).softmax(-1)
        b = b.flip(0)
        probs.append(((a+b)/2).tolist())
        gaps.append(float((a-b).abs().sum()/2))
    stats = dict(model=MODEL,revision=REV,load_s=ready-start,seconds=perf_counter()-ready,
                 order_tv=sum(gaps)/len(gaps),max_length=max(map(len,ids)))
    (out/'teacher.json').write_text(json.dumps(dict(**stats,probabilities=probs),allow_nan=False))
    print(stats,flush=True)
    return probs
