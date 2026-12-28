"""Paraphrase pairs with v9.2 replay, atomic commands and contextual wrappers."""
from random import Random
from pathlib import Path
import json
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
from experiments.ray92_data import generate as replay, render, WIDTH, VOCAB

ROOT = Path("runs/ray93")
FORMS = [
    ("first","1st","number one","in first place","at the top"),
    ("second","2nd","number two","in second place","runner-up"),
    ("third","3rd","number three","in third place","third overall"),
    ("fourth","4th","number four","in fourth place","last"),
    ("in the top two","among the first two","in the upper half"),
    ("in the bottom two","among the last two","in the lower half")]
PREFIX = ["finish ","rank ","place ","come in ","end up ","I want to finish ",
          "Choose the entry that comes ","Find anyone who ranks ","The target should be ",
          "Sorted by points, choose teams that finish ","By speed, find cars that place ",
          "By height, select towers that rank ","Using votes, keep candidates who come in ",
          "In order of size, select boxes that are ","By total wins, pick players who rank "]


def varied(p,r):
    stack = []
    for t in p:
        if t<=6:
            stack.append(r.choice(FORMS[t-1]))
        elif t==7:
            stack[-1] = r.choice(["not ","anywhere except ","anything but ","exclude "])+"("+stack[-1]+")"
        else:
            b,a = stack.pop(),stack.pop()
            prefix = r.choice({8:["both ",""],9:["either ",""],10:["exactly one of ","only one of "]}[t])
            stack.append("("+prefix+a+(" or " if t==9 else " and ")+b+")")
    return stack[0]


def generate():
    r = Random(93)
    old = iter(replay())
    for i in range(32000):
        a,b = next(old),next(old)
        if i%5<2:
            yield a
            yield b
            continue
        p = [1+(i//5)%6] if i%5==2 else [t for t in a[1] if t]
        code = p+[0]*(WIDTH-len(p))
        yield r.choice(PREFIX[:4])+render(p,i%2),code
        yield r.choice(PREFIX)+varied(p,r)+r.choice(["",".","!"]),code


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    rows = list(generate())
    blob = json.dumps(rows).encode()
    print(len(rows),len(set(q for q,_ in rows)),sha256(blob).hexdigest())
    with ZipFile(ROOT/"data.zip","w",ZIP_DEFLATED) as z:
        z.writestr("rows.json",blob)
