"""Independent decision generation and four-way supervision."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
from random import Random
from time import perf_counter
import torch

MODEL = 'Qwen/Qwen3-14B'
REV = '40c069824f4251a91eefaf281ebe4c544efd3e18'
SHARDS = ('e942bdbdf08857d16a8fef7d1dae9fceabeb4e84def6043485fe2f6f085dab0e', 'f7c9c6eee628f5ad831d2d1d292e120505e5fcadeb38f88b4d3c4cb86306ccf9', 'dfb8c5df9404b41ad6ae74e8b6b367135f017b4467b884cf71b17c71954f18a9', 'eab286fec759e3e59ab228621aefa0fef14ed56039e06f959e67257d5af7604d', '97f0dc2992e59da95c466eff6f4fd0c8335843bbc36ed5c913a6f5150748c0e6', '9e8e76a013cd5e253865b792991e0b410f869b136b3c500079b531b09198e99e', '0aee70ee6e91dc00d818804fb47f124d13ee4ad5b4a64553e09dbf9391cd5750', '0d6b92296e326d39bbbaeb32c3ec454ac606da843d4c8ffa8edf010b62b8c9e0')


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
             "generation_config.json",*(f"model-{i:05d}-of-00008.safetensors" for i in range(1,9))]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get,files))


from experiments.ray101_teacher import parse,prompts
from experiments.ray101_data import JUDGE,FITS,CRITERIA


@torch.inference_mode()
def generate():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    root = Path('qwen')
    fetch(root)
    tok = AutoTokenizer.from_pretrained(root,padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(root,dtype=torch.bfloat16).cuda().eval()

    def inputs(texts):
        texts = [tok.apply_chat_template([dict(role='user',content=t)],tokenize=False,
                 add_generation_prompt=True,enable_thinking=False) for t in texts]
        return tok(texts,padding=True,return_tensors='pt').to('cuda')

    tasks = list(prompts())
    rows,seen = [],set()
    rng = Random(102)
    for i in range(0,len(tasks),64):
        group = tasks[i:i+64]
        x = inputs([a[-1] for a in group])
        seq = model.generate(**x,max_new_tokens=96,do_sample=True,temperature=.9,top_p=.9)
        for (lang,topic,k,_),text in zip(group,tok.batch_decode(seq[:,x.input_ids.size(1):],skip_special_tokens=True)):
            pair = parse(text)
            if not pair or pair[0].casefold() in seen:
                continue
            q,d = pair
            seen.add(q.casefold())
            for criterion in (JUDGE,FITS,rng.choice(CRITERIA)):
                rows.append([criterion,q,d,lang,topic,k])
            rows.append([JUDGE,q,'',lang,topic,k])
        if i%512==0:
            print('generated',len(seen),flush=True)
    assert len(seen)>800
    ids = [tok.encode(c,add_special_tokens=False)[0] for c in 'ABCD']
    assert len(set(ids))==4
    for i in range(0,len(rows),48):
        group = rows[i:i+48]
        x = inputs([f'Choice: {q}\nBackground: {d}\nCriterion: {c}\nApply this criterion only. '
                    'A = yes. B = no. C = a necessary fact is missing. D = the facts are known but the outcome '
                    'is unpredictable or the tradeoff balanced. Answer one letter.' for c,q,d,*_ in group])
        logits = model(**x,use_cache=False,logits_to_keep=1).logits[:,-1,ids]
        for r,v in zip(group,(logits.float()/1.25).softmax(-1).tolist()):
            r.append(v)
    return rows
