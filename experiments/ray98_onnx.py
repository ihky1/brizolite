"""Profile the neural component only. Keep the same hybrid decoder."""
from pathlib import Path
import json
from time import perf_counter
import numpy as np
import torch
from onnxruntime import InferenceSession, SessionOptions
from onnxruntime.quantization import quantize_dynamic, QuantType
from experiments.ray_v97 import Scaled
from experiments.ray_v95 import decode,combine
from experiments.ray97_eval import panels,PRIMARY


def masks(s,b):
    paths = decode(s)
    logic = s.softmax(-1).gather(2,torch.tensor(paths)[:,:,None]).squeeze(-1).amin(1)
    return [combine(p,ps,l,d)['forced'] for p,ps,l,d in zip(paths,b.sigmoid().tolist(),logic.tolist(),
                                                           b.abs().sigmoid().amin(1).tolist())]


def bench(net):
    torch.set_num_threads(1)
    path = Path('runs/ray98')
    fp,quant = [str(path/f'{k}.onnx') for k in ('fp','int8')]
    sets,_ = panels()
    prompts = [q for k in PRIMARY for q,_ in sets[k]]
    ids = net.tok(prompts,padding='max_length',max_length=64,truncation=True,return_tensors='pt').input_ids
    assert (ids[:,-1]==net.tok.pad_token_id).all()
    torch.onnx.export(net,(ids[:1],),fp,input_names=['ids'],opset_version=18,dynamo=False)
    quantize_dynamic(fp,quant,weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gemm'])
    import onnx
    partial = str(path/'mlp.onnx')
    layers = [n.name for n in onnx.load(fp).graph.node if '/mlp/' in n.name and n.op_type=='MatMul']
    assert layers
    quantize_dynamic(fp,partial,weight_type=QuantType.QInt8,nodes_to_quantize=layers)
    opts = SessionOptions()
    opts.intra_op_num_threads = 1
    report = {}
    for key,file in [('torch',None),('fp',fp),('int8',quant),('mlp',partial)]:
        if file:
            session = InferenceSession(file,opts,providers=['CPUExecutionProvider'])
        elapsed,outputs = [],[]
        with torch.no_grad():
            for x in torch.cat([ids[:20],ids]).split(1):
                t = perf_counter()
                out = session.run(None,{'ids':x.numpy()}) if file else net(x)
                elapsed.append((perf_counter()-t)*1000)
                outputs.append(out)
        result = np.array(masks(*(torch.tensor(np.concatenate(v)) for v in zip(*outputs[20:]))))
        if not file:
            reference = result
        report[key] = dict(ms=np.percentile(elapsed[20:],[50,95]).tolist(),n=len(ids),
                           agreement=float((result==reference).mean()),bytes=Path(file).stat().st_size if file else None)
        print(key,report[key],flush=True)
    return report


if __name__=='__main__':
    import sys
    if '--baseline' in sys.argv:
        model = Scaled('68m_base').restore()
    else:
        from experiments.ray_v98 import restore
        model = restore(17)
    info = bench(model)
    Path('runs/ray98/onnx.json').write_text(json.dumps(info,indent=2))
