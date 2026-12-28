"""Balanced roots and paired realizations of one postfix program."""
import json
from hashlib import sha256
from random import Random
from zipfile import ZipFile,ZIP_DEFLATED
from pathlib import Path
from experiments.ray91_data import VOCAB,HELD,evaluate

ROOT = Path("runs/ray92")
WIDTH = 11


def tree(r,d,op=None):
    if not d:
        return [r.randint(1,6)]
    op = op or r.randint(7,10)
    if op==7:
        return tree(r,d-1)+[7]
    left,right = d-1,r.randrange(d)
    if r.randrange(2):
        left,right = right,left
    return tree(r,left)+tree(r,right)+[op]


def valid(p):
    stack = []
    for t in p:
        if t<=6:
            stack.append([t])
        elif t==7:
            stack[-1].append(t)
        else:
            b,a = stack.pop(),stack.pop()
            if t==9 and len(a)==len(b)==1 and tuple(sorted(a+b)) in HELD:
                return False
            if t==10 and len(a)==2 and a[-1]==7 and len(b)==1 and max(a[0],b[0])<=4:
                return False
            if t==8 and a[-1]==10 and b[-1]==7:
                return False
            stack.append(a+b+[t])
    return len(p)<=WIDTH and evaluate(p) not in (0,15)


def render(p,style):
    stack = []
    for t in p:
        if t<=6:
            w = VOCAB[t]
            if t==4 and style:
                w = "last"
            stack.append(("in the " if t>=5 else "")+w)
        elif t==7:
            stack[-1] = ("anywhere except " if style else "not ")+"("+stack[-1]+")"
        else:
            b,a = stack.pop(),stack.pop()
            prefix = {8:"both " if style else "",9:"either " if style else "",10:"exactly one of "}[t]
            stack.append("("+prefix+a+(" or " if t==9 else " and ")+b+")")
    q = stack[0]
    return q[1:-1] if q.startswith("(") else q


def generate(n=32000):
    r = Random(92)
    for i in range(n):
        while True:
            p = tree(r,1+(i//4)%4,7+i%4)
            if valid(p):
                break
        for style in range(2):
            yield r.choice(["finish ","place ","rank ","come in "])+render(p,style),p+[0]*(WIDTH-len(p))


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    rows = list(generate())
    blob = json.dumps(rows).encode()
    print(len(set(q for q,_ in rows)),sha256(blob).hexdigest())
    with ZipFile(ROOT/"data.zip","w",ZIP_DEFLATED) as z:
        z.writestr("rows.json",blob)
