"""Experimental CPU graph for a Rust/C++ host. Binary Yes/No, one text per request."""
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter_ns as tick

import numpy as np
import torch
import onnxruntime as ort

from brizolite.v3 import NanoV3
from brizolite.logic61 import generate
from experiments.latency62 import measure

OUT = Path("runs/v66")


class JointGraph(torch.nn.Module):
    def __init__(self,model):
        super().__init__()
        self.encoder,self.head = model.encoder,model.reader
        self.temperature = model.yes_no_temperature

    def forward(self,ids,mask):
        h = self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state
        pooled = (h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        scores = self.head(None,None,torch.cat((h[:,0],pooled),-1))
        return (scores.reshape(-1,2)/self.temperature).softmax(-1)


@torch.no_grad()
def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(2)
    folder = OUT/"full"
    if not folder.exists():
        folder = Path("checkpoints/nano-v6.5/semantic")
    model = NanoV3("joint",".ettin").restore(folder/"joint-17.safetensors")
    graph = JointGraph(model).eval()
    rows = list(generate("transfer"))
    groups = Random(62).sample([rows[i:i+8] for i in range(0,len(rows),8)],130)
    def inputs(state,qs):
        assert all(list(q["criteria"].values())==["Yes","No"] and not q["open_set"] for q in qs.values())
        b = model.tokenizer(model.paths(state,qs),padding=True,return_tensors="np")
        if b.input_ids.shape[1]>128:
            raise ValueError("128 token limit")
        return {"ids":b.input_ids,"mask":b.attention_mask}
    sample = inputs(rows[0]["state"],rows[0]["questions"])
    path = Path("runs/joint66.onnx")
    axes = {k:{0:"candidates",1:"tokens"} for k in sample}
    torch.onnx.export(graph,tuple(map(torch.from_numpy,sample.values())),str(path),dynamo=False,
                      opset_version=18,input_names=list(sample),output_names=["probs"],
                      dynamic_axes={**axes,"probs":{0:"questions"}})
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning","0")
    session = ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
    def native(state,qs):
        probs = session.run(None,inputs(state,qs))[0]
        return {k:dict(zip(q["criteria"],p.tolist())) for (k,q),p in zip(qs.items(),probs,strict=True)}
    def vector(state,qs):
        batch = inputs(state,qs)
        probs = graph(*(torch.from_numpy(t) for t in batch.values()))
        return {k:dict(zip(q["criteria"],p)) for (k,q),p in zip(qs.items(),probs.tolist(),strict=True)}
    raw = measure(model.predict,groups)
    vectorized = measure(vector,groups)
    cpu = measure(native,groups)
    timings = []
    errors = []
    flips = 0
    vector_errors,vector_flips = [],0
    for i,group in enumerate(groups):
        for count in (1,8):
            qs = {r["op"]:r["questions"]["logic"] for r in (group if count==8 else [group[i%8]])}
            state = group[0]["state"]
            start = tick()
            batch = inputs(state,qs)
            mid = tick()
            session.run(None,batch)
            end = tick()
            if count==1:
                timings.append([(mid-start)/1e6,(end-mid)/1e6])
            a,b = model.predict(state,qs),native(state,qs)
            v = vector(state,qs)
            for k in qs:
                vector_errors.append(abs(a[k]["true"]-v[k]["true"]))
                vector_flips += max(a[k],key=a[k].get)!=max(v[k],key=v[k].get)
                errors.append(abs(a[k]["true"]-b[k]["true"]))
                flips += max(a[k],key=a[k].get)!=max(b[k],key=b[k].get)
    report = dict(weights=str(folder),torch=torch.__version__,ort=ort.__version__,fast=model.tokenizer.is_fast,
                  pytorch=raw,vectorized=vectorized,vector_max_error=max(vector_errors),vector_flips=vector_flips,onnx=cpu,median_input_graph_ms=np.median(timings,0).tolist(),
                  max_error=max(errors),flips=flips,answers=len(errors))
    print(report)
    assert not (flips or vector_flips) and max(errors+vector_errors)<1e-4
    (folder.parent/"native.json" if folder.parent==OUT else Path("runs/pilot66.json")).write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
