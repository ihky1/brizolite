"""Small text-only features. No answer probabilities, source names or labels."""
from collections import Counter
import re
import hashlib
from experiments.ray152_format import parse,render,compile_claims,np
from experiments.ray15_format import compatibility


def words(s):
    return re.findall(r"[\w']+",s.casefold())


def overlap(a,b):
    return sum((Counter(a)&Counter(b)).values())/max(1,len(a))


def fidelity(q,a,claim):
    # Compare question and candidate to the proposed proposition.
    src,ans,dst = words(q),words(a),words(claim)
    polar = ans in (['yes'],['no'])
    if src[:2] and src[0]=='which' and len(src)>1 and src[1] in ('person','individual','worker','student','participant','candidate'):
        src = src[2:]
    elif src and src[0] in ('who','what','which'):
        src = src[1:]
    expected = src+([] if polar else ans)
    neg = lambda w:sum(t in ('not','no','never','false','neither','without') or t.endswith("n't") for t in w)
    order = lambda seq:[t for t in seq if t not in ('is','that','the','true','false','a','an','it','was','were','are')]
    pairs = lambda seq:list(zip(seq,seq[1:]))
    role = order(src)
    mapped = [x for x in order(dst) if x in role]
    return [overlap(expected,dst),overlap(dst,expected),overlap(role,mapped),
            overlap(pairs(role),pairs(mapped)),float(role==mapped),
            float(neg(src)+int(ans==['no'])==neg(dst)),float(polar or overlap(ans,dst)==1),
            float(polar),float(dst[:len(ans)]==ans),float(dst[-len(ans):]==ans),
            abs(len(expected)-len(dst))/max(len(expected),1),
            float(bool(set(src)&{'except','unless','nor','neither'}))]


def lessons(held=False):
    """Minimal corruptions on disjoint predicate and name vocabularies."""
    names = ['Nora','Ivan','Lea','Eli'] if held else ['Ali','Sam','Kay','Drew','Ash','Jo','Eve','Gil']
    verbs = ['repaired','received','found','lost'] if held else ['opened','closed','sent','bought','sold','carried','delivered','took']
    nouns = ['parcel','badge'] if held else ['letter','book','key','bag','ticket']
    rows = []
    for i,a in enumerate(names):
        b = names[(i+1)%len(names)]
        for verb in verbs:
            for noun in nouns:
                for neg in ('','never '):
                    stem = f'{neg}{verb} the {noun}'
                    for lead in ('Who ','Which person '):
                        q = lead+stem+'?'
                        rows.extend([(q,a,f'{a} {stem}.',1),(q,a,f'{b} {stem}.',0),
                                     (q,a,f'{a} {verb if neg else "never "+verb} the {noun}.',0),
                                     (q,a,f'{a} {neg}{verb} the package.',0)])
                q = f'Is the {noun} {verb}?'
                for ans,label,other in [('Yes','true','false'),('No','false','true')]:
                    rows.extend([(q,ans,f'It is {label} that the {noun} is {verb}.',1),
                                 (q,ans,f'It is {other} that the {noun} is {verb}.',0)])
                q = f'Who said {a} followed {b}?'
                rows.extend([(q,a,f'{a} said {a} followed {b}.',1),
                             (q,a,f'{a} said {b} followed {a}.',0)])
                q = f'Which category best describes the {noun}?'
                rows.extend([(q,a,f'The category that best describes the {noun} is {a}.',1),
                             (q,a,f'The category that best describes the {noun} is {b}.',0)])
    return rows


def encode(d,q,opts,matrix):
    prompts,k = compile_claims(d,q,opts,matrix)
    if k:
        checks = [fidelity(q,a,render(q,a,k)) for a in opts]
    else:
        checks = [[0.]*12 for _ in opts]
    context = words(d)
    question = words(q)
    answers = [words(a) for a in opts]
    sizes = [len(a) for a in answers]
    features = [len(opts)/6,len(context)/120,len(question)/40,min(sizes)/20,max(sizes)/20,
                sum(sizes)/len(sizes)/20,float(set(opts)=={'Yes','No'}),
                float('Cannot be determined' in opts),float(not d),
                float(bool(set(context+question)&{'not','never','no','without','unless','neither'})),
                overlap(question,context),np.mean([overlap(a,context) for a in answers])]
    features += [float(k==j) for j in range(6)]
    hashed = np.zeros(128)
    for token in question[:5]+[f'pair_{x}_{y}' for x,y in zip(question,question[1:])][:5]:
        hashed[int.from_bytes(hashlib.sha256(token.encode()).digest()[:2],'big')%128] = 1.
    return prompts,k,checks,features+hashed.tolist()
