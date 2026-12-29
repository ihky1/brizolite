"""CPU verification on the first square of every template, no training."""
import json
import torch
from experiments.ray12_data import BASE,CKPT,encode
from experiments.ray11_holdout import held
from experiments.ray_v12 import Decision,ARMS,inputs,split,load_file,AutoModelForCausalLM,AutoTokenizer


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    indices = [80*i+j for i in range(8) for j in range(4)]
    pairs = [p for _,g in held() for p in g]
    examples = [pairs[i] for i in indices]
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(BASE,local_files_only=True,
        dtype=torch.float32,attn_implementation='sdpa').eval()
    a,b = [tok.encode(t,add_special_tokens=False)[0] for t in ('Yes','No')]
    rows = encode(tok,examples)
    print(tok.decode(rows[0]),flush=True)
    original,prob,ids_top,alternative = [],[],[],[]
    for i in range(0,len(examples),4):
        ids,last = inputs(rows[i:i+4],'cpu')
        logits = lm(ids,use_cache=False).logits[torch.arange(4),last]
        original.extend((logits[:,a]-logits[:,b]).tolist())
        prob.extend(logits.softmax(1)[:,[a,b]].sum(1).tolist())
        ids_top.extend(logits.argmax(1).tolist())
        other = [tok.apply_chat_template([dict(role='user',content='Context: '+d+'\nQuestion: '+q+'\nAnswer Yes or No only.')],
                 enable_thinking=False,add_generation_prompt=True) for d,q in examples[i:i+4]]
        inputs2,l2 = inputs(other,'cpu')
        result = lm(inputs2,use_cache=False).logits[torch.arange(4),l2]
        alternative.extend((result[:,a]-result[:,b]).tolist())
    prefix,tail,w = split(lm,tok)
    heads = {}
    for arm in ARMS:
        net = Decision(tail,w,arm).eval()
        if arm!='base':
            state = {}
            for file in CKPT.glob(arm+'-*.safetensors'):
                state.update(load_file(file))
            assert set(state)=={k for k,p in net.named_parameters() if p.requires_grad}
            net.load_state_dict(state,strict=False)
        heads[arm] = net
    checks = {k:[] for k in heads}
    for i in range(0,len(rows),4):
        ids,last = inputs(rows[i:i+4],'cpu')
        h = prefix(ids,use_cache=False).last_hidden_state
        for arm,net in heads.items():
            checks[arm].extend(net(h,last).tolist())
    report = dict(indices=indices,native=original,alternative=alternative,yes_no_mass=prob,
                  top=[tok.decode([i]) for i in ids_top],arms={})
    for arm,z in checks.items():
        gpu = torch.tensor(json.loads((CKPT/f'{arm}.json').read_text())['transfer'])[indices]
        x = torch.tensor(z)
        report['arms'][arm] = dict(logits=z,mae_vs_gpu=float((x-gpu).abs().mean()),
            matching_signs=int(((x>0)==(gpu>0)).sum()))
    report['maximum_native_error'] = max(abs(x-y) for x,y in zip(original,checks['base']))
    assert report['maximum_native_error']<.001
    (CKPT/'audit.json').write_text(json.dumps(report,indent=2))
    print(report['maximum_native_error'],sum(x>0 for x in original),sum(x>0 for x in alternative))


if __name__=='__main__':
    main()
