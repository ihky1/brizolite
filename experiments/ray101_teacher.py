"""Generate new scenarios, then rescore without the generation hints."""
from random import Random
from pathlib import Path
import torch
from experiments.ray10_teacher import fetch
from experiments.ray101_data import TOPICS,CRITERIA,JUDGE,FITS


def prompts():
    rng = Random(101)
    for topic in TOPICS:
        for language in ('English','Ukrainian','Spanish','French'):
            for i in range(18):
                hint = ('benefits clearly outweigh costs','risks clearly outweigh benefits',
                        'a difficult tradeoff with missing information')[i%3]
                if i>=16:
                    hint = 'an absurd physically impossible proposal involving incompatible abstract objects'
                who = rng.choice(('artist','student','parent','driver','engineer','writer','athlete','chef'))
                yield language,topic,i,(
                    f'Invent a first-person everyday decision about {topic} for a {who}. Write in {language}. '
                    f'Make it {hint}. Output only a short yes/no question and one sentence of background '
                    'separated by a vertical bar. No labels, advice or answer. Format: question? | situation')


def parse(text):
    parts = text.strip().split('|')
    if len(parts)!=2:
        return None
    q,d = (x.strip(' \n*"') for x in parts)
    return (q,d) if len(q)>6 and len(d)>8 and '?' in q else None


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
    rng = Random(101)
    for i in range(0,len(tasks),64):
        group = tasks[i:i+64]
        x = inputs([a[-1] for a in group])
        seq = model.generate(**x,max_new_tokens=96,do_sample=True,temperature=.85,top_p=.9)
        for (lang,topic,k,_),text in zip(group,tok.batch_decode(seq[:,x.input_ids.size(1):],skip_special_tokens=True)):
            pair = parse(text)
            if not pair or pair[0].lower() in seen:
                continue
            q,d = pair
            seen.add(q.lower())
            for criterion in (JUDGE,FITS,rng.choice(CRITERIA)):
                rows.append([criterion,q,d,None,lang])
            if k%4==0:
                rows.append([JUDGE,q,'',None,lang])
        if i%512==0:
            print('generated',i+len(group),len(seen),flush=True)
    assert len(seen)>500
    labels = [tok.encode(w,add_special_tokens=False) for w in ('Yes','No','Unclear')]
    assert all(len(v)>=1 for v in labels) and len({v[0] for v in labels})==3
    for i in range(0,len(rows),48):
        group = rows[i:i+48]
        x = inputs([f'Choice: {q}\nBackground: {d}\nCriterion: {c}\nApply only this criterion. '
                    'Reply Yes, No or Unclear if information is insufficient.' for c,q,d,_,_ in group])
        logits = model(**x,use_cache=False,logits_to_keep=1).logits[:,-1,[l[0] for l in labels]]
        prob = (logits.float()/1.4).softmax(-1)
        for row,y in zip(group,(prob[:,0]+.5*prob[:,2]).tolist()):
            row[3] = y
    return rows
