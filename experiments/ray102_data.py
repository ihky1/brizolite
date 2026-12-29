"""One changing fact per contrast, with independent split by domain."""
from random import Random
from experiments.ray101_data import JUDGE,FITS,TOPICS

FACTS = {
'English': (
'My budget is {b}. The cost is {c}. I need {t} hours and have {h} available.',
['The evidence strongly favors it.','The evidence strongly opposes it.','A crucial fact is missing.','All relevant facts are known but the outcome is unpredictable.']),
'Ukrainian': (
'Мій бюджет — {b}. Вартість — {c}. Потрібно {t} годин, маю {h}.',
['Усі дані переконливо свідчать на користь цього.','Усі дані переконливо свідчать проти цього.','Бракує ключового факту.','Усі факти відомі, але результат непередбачуваний.']),
'French': (
"Mon budget est de {b}. Le coût est de {c}. Il me faut {t} heures et j’en ai {h}.",
['Les faits sont clairement favorables.','Les faits sont clairement défavorables.','Une information essentielle manque.','Tous les faits sont connus mais le résultat est imprévisible.']),
'Spanish': (
'Mi presupuesto es de {b}. El coste es de {c}. Necesito {t} horas y tengo {h}.',
['Los datos son claramente favorables.','Los datos son claramente desfavorables.','Falta un dato esencial.','Conozco todos los datos pero el resultado es imprevisible.'])}
COST = 'Is the cost within the budget?'
TIME = 'Is there enough time available?'


def split(topic):
    i = TOPICS.index(topic)
    return 'train' if i<26 else 'cal' if i<29 else 'test'


def family(c):
    return {JUDGE:'advice',FITS:'feasibility',COST:'cost',TIME:'time'}.get(c,'other')


def variants(q,lang,i,held=False):
    template,facts = FACTS[lang]
    if held:
        template = UNSEEN[lang]
    rng = Random(q+str(i))
    b,h = rng.randrange(25,2000),rng.randrange(2,40)
    def render(cost,time):
        return template.format(b=b,c=cost,t=time,h=h)
    advice = [render(b,h)+' '+f for f in facts]
    if i%2==0:
        note = {'English':'The only condition is staying within my budget.',
                'Spanish':'La única condición es respetar mi presupuesto.',
                'Ukrainian':'Єдина умова — вкластися у бюджет.',
                'French':'La seule condition est de respecter mon budget.'}[lang]
        advice[:2] = [note+' '+render(price,h) for price in (b-i-1,b+i+1)]
    for c,contexts in [
        (COST,[render(b-i-1,h),render(b+i+1,h)]),
        (TIME,[render(b,h-1),render(b,h+1)]),
        (JUDGE,advice)]:
        for label,d in enumerate(contexts):
            yield (c,q,d,[float(j==label) for j in range(4)])


def build(rows):
    parts = {k:[] for k in ('train','cal','test')}
    natural = {k:[] for k in parts}
    for c,q,d,lang,topic,k,soft in rows:
        part = split(topic)
        natural[part].append((c,q,d,soft))
        if c==JUDGE and d and k<16:
            for i in range(1,11):
                parts[part].extend(variants(q,lang,i,part=="test"))
    return parts,natural

# Distinct wording for the transfer diagnostic. Same units and comparison.
UNSEEN = {
'English':'I can spend {b} and spare {h} hours. The plan requires {c} and takes {t} hours.',
'Ukrainian':'Можу витратити {b} і виділити {h} годин. План потребує {c} і триватиме {t} годин.',
'French':'Je peux dépenser {b} et consacrer {h} heures. Ce projet demande {c} et dure {t} heures.',
'Spanish':'Puedo gastar {b} y dedicar {h} horas. El proyecto exige {c} y dura {t} horas.'}
