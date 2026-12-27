"""Labeled English commands. Slot positions are supervision, never inputs to the binder."""
from dataclasses import dataclass
from random import Random
import re

KINDS = ("move","add","remove","swap","copy","gate")
OPS = [(k,n) for k,max_n in zip(KINDS,(4,2,2,1,1,1)) for n in range(1,max_n+1)]
UNARY = (4,5,6,7)
TRAIN = {
"move": ("move {n} from {a} to {b}", "send {n} units to {b} from {a}", "take {n} out of {a} and put them in {b}", "transfer {n} from {a} into {b}", "give {b} {n} from {a}", "{a} should send {n} to {b}"),
"add": ("add {n} to {a}", "increase {a} by {n}", "put {n} more in {a}", "{a} needs {n} extra", "give {a} another {n}", "raise the count at {a} by {n}"),
"remove": ("remove {n} from {a}", "decrease {a} by {n}", "take {n} out of {a}", "reduce {a} by {n}", "{a} should lose {n}", "subtract {n} from {a}"),
"swap": ("swap {a} and {b}", "exchange the counts of {a} and {b}", "switch {a} with {b}", "trade the contents of {a} and {b}", "let {a} and {b} swap places", "{a} and {b} should exchange amounts"),
"copy": ("copy {a} to {b}", "make {b} match {a}", "set {b} equal to {a}", "replicate the count of {a} in {b}", "{b} should have the same count as {a}", "use the value of {a} for {b}"),
"gate": ("move one from {a} to {b} if {a} has more", "only if {a} exceeds {b} send one from {a} to {b}", "give {b} one from {a} only when {a} is higher", "if {b} has less than {a} transfer one from {a} to {b}", "send one to {b} from {a} if {a} is ahead", "{a} should give one to {b} if it has more"),
}
HELD = {
"move": ("deliver {n} to {b} using stock from {a}", "let {a} pass {n} units over to {b}"),
"add": ("stock {a} with {n} additional units", "top up {a} by {n}"),
"remove": ("deduct {n} units at {a}", "lower the balance of {a} by {n}"),
"swap": ("have {a} trade balances with {b}", "interchange what {a} and {b} hold"),
"copy": ("bring {b} to the same level as {a}", "duplicate the balance at {a} over in {b}"),
"gate": ("provided {a} holds more than {b} let it pass one to {b}", "if the balance in {b} is lower than in {a} send it one from {a}"),
}
POOL = ("Ada Ben Cara Dawn Eli Finn Gail Hugo Iris Jack Kai Lena Mona Nick Omar Pia Quinn Ravi Sara Theo Uma Vic Will Xena Yara Zane").split()
FRESH = ("Rome Paris London Berlin Oslo Tokyo Madrid Lisbon Denver Lima Dublin Cairo Prague Seoul Milan Sydney Riga Vienna Porto Boston Tallinn York Bern Delhi").split()
WORD = re.compile(r"[A-Za-z0-9_]+")


@dataclass
class Row:
    text: str
    op: int
    a: int
    b: int


def command(rng,names,action,held=False):
    op,i,j = action
    k,n = OPS[op]
    a,b = names[i],names[j]
    template = rng.choice((HELD if held else TRAIN)[k])
    text = template.format(a=a,b=b,n=n)
    other = [x for x in names if x not in (a,b)]
    if other and rng.random()<.35:
        x = rng.choice(other)
        text = f"leave {x} alone and {text}" if rng.random()<.5 else f"{text} but keep {x} unchanged"
    text = rng.choice(("", "please ", "could you ", "for this round ", "I need you to "))+text+"."
    words = WORD.findall(text)
    return Row(text,op,words.index(a),words.index(b))


def sample_action(rng,size,op=None):
    if op is None:
        op = rng.randrange(len(OPS))
    a,b = rng.sample(range(size),2)
    return op,a,a if op in UNARY else b


def training_rows(count=24576):
    rng = Random(1707)
    for i in range(count):
        names = rng.sample(POOL,rng.randint(2,16))
        yield command(rng,names,sample_action(rng,len(names),i%len(OPS)))


def step(state,action):
    op,a,b = action
    k,n = OPS[op]
    s = list(state)
    if k=="add":
        s[a]+=n
    elif k=="remove":
        s[a]-=n
    elif k=="move" or (k=="gate" and state[a]>state[b]):
        s[a]-=n
        s[b]+=n
    elif k=="copy":
        s[b]=state[a]
    elif k=="swap":
        s[a],s[b] = state[b],state[a]
    return tuple(s) if min(s)>=0 and max(s)<=7 else tuple(state)


def scenarios(size,count=128,length=100,held=True):
    rng = Random(71000+size)
    lang = Random(72000+size)
    for _ in range(count):
        names = rng.sample(FRESH,size)
        state = tuple(rng.randrange(8) for _ in names)
        actions = [sample_action(rng,size) for _ in range(length)]
        yield names,state,actions,[command(lang,names,a,held) for a in actions]
