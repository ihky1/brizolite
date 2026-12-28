"""Local Alchemy game. Only execution exposes the simulator outcome."""
import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

HERE = Path(__file__).resolve().parent
FILES = {"/":HERE/"index.html","/ui.js":HERE/"ui.js","/style.css":HERE/"style.css",
         **{"/"+k:HERE.parent/"brand/ray"/k for k in ("logo.svg","mark.svg")}}
LOCK = Lock()


@lru_cache(maxsize=1)
def models():
    import torch
    from experiments.ray_v93 import Decomposer
    from experiments.prism10_demo import Search
    torch.set_num_threads(3)
    return Decomposer("parser",17).restore(17),Search()


def moves(state):
    from experiments.prism09_demo import legal
    from experiments.prism08_data import ORD
    for (op,i,j),after in legal(state):
        if i>=4 or j>=4 or op==13:
            continue
        n = len(state[i])-len(after[i])
        if i!=j:
            text = f"Pour the {ORD[i]} beaker into the {ORD[j]} beaker."
        else:
            text = f"Remove {n} unit{'s' if n!=1 else ''} from the {ORD[i]} beaker."
        yield dict(src=i,dest=j,amount=n,text=text),after


def ranks(state):
    return [1+sum((len(t),-j)>(len(s),-i) for j,t in enumerate(state[:4])) for i,s in enumerate(state[:4])]


def game(data):
    state,target,rule = (data[k] for k in ("state","target","rule"))
    if (not isinstance(state,list) or len(state)!=4 or
        any(not isinstance(s,str) or len(s)>4 or set(s)-set("rygopb") for s in state)
        or type(target) is not int or target not in range(4)
        or not isinstance(rule,str) or not 1<=len(rule.strip())<=120):
        raise ValueError("Invalid state or rule")
    ray,prism = models()
    from experiments.ray92_plan import forecast
    state = state+[""]*3
    actions = list(moves(state))
    start = perf_counter()
    mask,program = ray.infer([rule.strip()])[0]
    elapsed = (perf_counter()-start)*1000
    def describe(s):
        if s is None:
            return None
        order = ranks(s)
        return dict(state=s[:4],ranks=order,match=bool(mask & (1<<(order[target]-1))) if mask is not None else None)
    if "move" in data:
        idx = data["move"]
        if type(idx) is not int or idx not in range(len(actions)):
            raise ValueError("Invalid action")
        return describe(actions[idx][1])
    start = perf_counter()
    predictions = forecast(prism,[state]*len(actions),[a["text"] for a,_ in actions]) if actions else []
    elapsed_p = (perf_counter()-start)*1000
    items = [dict(**a,id=i,pred=describe(p)) for i,((a,_),p) in enumerate(zip(actions,predictions,strict=True))]
    # A Boolean goal gives equal value to all satisfying forecasts.
    items.sort(key=lambda a:(not (a["pred"] and a["pred"]["match"]),a["pred"] is None,
                             a["src"]==a["dest"],a["id"]))
    best = next((a["id"] for a in items if a["pred"] and a["pred"]["match"]),None)
    return dict(actions=items,best=best,program=program,allowed=None if mask is None else
                [i+1 for i in range(4) if mask&(1<<i)],current=describe(state),ray=elapsed,prism=elapsed_p)


class Handler(BaseHTTPRequestHandler):
    def send(self,content,kind="application/json",status=200):
        if not isinstance(content,bytes):
            content = json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(content)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        path = FILES.get(self.path.split("?")[0])
        if not path:
            return self.send_error(404)
        self.send(path.read_bytes(),mimetypes.guess_type(path.name)[0])

    def do_POST(self):
        if self.path not in ("/game","/decide") or self.headers.get_content_type()!="application/json":
            return self.send_error(400)
        try:
            n = int(self.headers["Content-Length"])
            if not 0<n<=8192:
                raise ValueError()
            data = json.loads(self.rfile.read(n))
            with LOCK:
                from .decisions import decide
                result = game(data) if self.path=="/game" else decide(data, models)
        except (ValueError,TypeError,KeyError):
            return self.send(dict(error="Invalid input"),status=400)
        except Exception as exc:
            print(repr(exc),flush=True)
            return self.send(dict(error="Check .ettin and local Ray / Prism weights"),status=500)
        self.send(result)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8766)
    os.chdir(HERE.parent)
    server = ThreadingHTTPServer(("127.0.0.1",parser.parse_args().port),Handler)
    print(f"http://127.0.0.1:{server.server_port}",flush=True)
    server.serve_forever()
