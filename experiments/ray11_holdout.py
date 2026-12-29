"""Private-to-eval templates. Each square has two mutually exclusive answers."""
from random import Random

# First question is true for the higher value unless explicitly reversed.
DOMAINS = [
    ('resource','There are {v} charged batteries for {m} lamps. Each lamp takes one.',
     'Can every lamp run at once?', 'Must at least one lamp go without power?',True),
    ('duration','The recording lasts {v} minutes. There are {m} minutes until dinner.',
     'Will the recording still be playing when dinner starts if I start it now?',
     'Will playback finish before dinner if I start it now?',True),
    ('distance','The trail to the hut is {v} km. My remaining range is {m} km.',
     'Can I reach the hut without recharging?', 'Would I run out of charge on the way?',False),
    ('sorting','Bin R holds IDs strictly below {m}. This label reads {v}.',
     'Should this label go into R?', 'Does this label belong outside R?',False),
    ('resource_uk','На {m} саджанців є {v} горщиків. Кожному потрібен окремий горщик.',
     'Чи залишиться хоча б один саджанець без горщика?', 'Чи можна посадити всі саджанці?',False),
    ('duration_uk','До початку вистави {m} хвилин. Дорога займає {v} хвилин.',
     'Якщо вийти зараз, чи прийду до початку?', 'Якщо вийти зараз, чи запізнюся?',False),
    ('distance_es','El faro queda a {m} kilómetros. La autonomía es de {v} kilómetros.',
     '¿Podré llegar al faro sin repostar?', '¿Se agotará el combustible antes de llegar?',True),
    ('sorting_fr','Les dossiers au-dessus de {m} points sont prioritaires. Ce dossier a {v} points.',
     'Ce dossier est-il prioritaire ?', 'Ce dossier est-il non prioritaire ?',True)]


def held():
    rng = Random(11001)
    for name,d,q,r,high in DOMAINS:
        for mid in rng.sample(range(10,89),20):
            offset = rng.randint(1,9)
            values = [mid+offset,mid-offset]
            if not high:
                values.reverse()
            yield name,[(d.format(v=v,m=mid),t) for v in values for t in (q,r)]
