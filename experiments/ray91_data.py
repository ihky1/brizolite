"""Generate supervised postfix programs and independent truth masks."""
from random import Random
from pathlib import Path
import json
from hashlib import sha256
from zipfile import ZipFile,ZIP_DEFLATED

ROOT = Path("runs/ray91")
VOCAB = ("PAD","first","second","third","fourth","top two","bottom two","NOT","AND","OR","XOR")
MASK = (0,1,2,4,8,3,12)
HELD = {(1,3),(2,4),(1,4),(2,3)}


def evaluate(program):
    stack = []
    ended = False
    for t in program:
        if t==0:
            ended = True
        elif ended:
            return None
        elif 1<=t<=6:
            stack.append(MASK[t])
        elif t==7 and stack:
            stack[-1] ^= 15
        elif t in (8,9,10) and len(stack)>=2:
            b,a = stack.pop(),stack.pop()
            stack.append({8:a&b,9:a|b,10:a^b}[t])
        else:
            return None
    return stack[0] if len(stack)==1 else None


def expr(r,depth):
    if not depth or r.random()<.14:
        a = r.randint(1,6)
        word = VOCAB[a]
        if a==4 and r.random()<.4:
            word = "last"
        if a>=5:
            word = r.choice(["in the ","among the "])+word
        return word,[a]
    op = r.choice([7,8,9,10])
    a,x = expr(r,depth-1)
    if op==7:
        return r.choice(["not ","anywhere except "])+"("+a+")",x+[7]
    b,y = expr(r,depth-1)
    if op==9 and len(x)==len(y)==1 and tuple(sorted(x+y)) in HELD:
        op = 8
    if op==8:
        text = r.choice(["both ",""])+a+" and "+b
    elif op==9:
        text = r.choice(["either ",""])+a+" or "+b
    else:
        text = "exactly one of "+a+" and "+b
    return "("+text+")",x+y+[op]


def generate(n=64000):
    r = Random(91)
    for _ in range(n):
        while True:
            text,code = expr(r,r.choice([1,2,2,2]))
            if evaluate(code) not in (0,15) and not (code[-1]==10 and code[1:2]==[7]):
                break
        if text.startswith("(") and text.endswith(")") and r.random()<.5:
            text = text[1:-1]
        yield r.choice(["finish ","place ","come in ","rank "])+text,code+[0]*(7-len(code))


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    rows = list(generate())
    blob = json.dumps(rows).encode()
    print(len(set(q for q,_ in rows)),sha256(blob).hexdigest())
    with ZipFile(ROOT/"data.zip","w",ZIP_DEFLATED) as z:
        z.writestr("rows.json",blob)


if __name__=="__main__":
    main()
