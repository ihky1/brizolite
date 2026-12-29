"""Public synthetic, balanced, one-fact pairs. No training data or private examples."""
import getpass
import json
from pathlib import Path
from time import perf_counter
import requests

ROOT = Path('runs/ray103')
LANG = ('en','uk','es','fr')
# Family, positive/negative substitution, four matched language versions.
CASES = [
('capacity','14','9',
 'The lift carries {} people. There are 12 of us.|Can we all ride at once?',
 'Ліфт вміщує {} осіб. Нас 12.|Усі помістимося за один раз?',
 'El ascensor admite a {} personas. Somos 12.|¿Podemos subir todos a la vez?',
 'L’ascenseur accepte {} personnes. Nous sommes 12.|Pouvons-nous monter ensemble ?'),
('capacity','3','6',
 'I need {} boxes of 4 tiles each. I have 16 tiles.|Do I have enough tiles?',
 'Треба {} коробки по 4 плитки. Маю 16 плиток.|Чи вистачить плиток?',
 'Necesito {} cajas de 4 baldosas. Tengo 16 baldosas.|¿Son suficientes?',
 'Il faut {} cartons de 4 carreaux. J’ai 16 carreaux.|Est-ce suffisant ?'),
('time','15:30','16:30',
 'The last entry is at 16:00. I arrive at {}.|Am I in time?',
 'Останній вхід о 16:00. Я прибуду о {}.|Чи встигну зайти?',
 'La última entrada es a las 16:00. Llego a las {}.|¿Llego a tiempo?',
 'Dernière entrée à 16:00. J’arrive à {}.|Suis-je à temps ?'),
('time','25','55',
 'It is 08:15. The walk takes {} minutes.|Will I arrive before 09:00?',
 'Зараз 08:15. Дорога пішки займає {} хвилин.|Чи прибуду до 09:00?',
 'Son las 08:15. El paseo dura {} minutos.|¿Llegaré antes de las 09:00?',
 'Il est 08:15. Le trajet dure {} minutes.|Arriverai-je avant 09:00 ?'),
('exception','B','A',
 'Every gate except {} is open.|Is gate A open?',
 'Усі ворота, крім {}, відчинені.|Ворота A відчинені?',
 'Todas las puertas salvo {} están abiertas.|¿Está abierta la puerta A?',
 'Toutes les portes sauf {} sont ouvertes.|La porte A est-elle ouverte ?'),
('exception','7','5',
 'Only locker {} has no key.|Does locker 5 have a key?',
 'Лише шафка {} не має ключа.|Шафка 5 має ключ?',
 'Solo la taquilla {} no tiene llave.|¿Tiene llave la taquilla 5?',
 'Seul le casier {} est sans clé.|Le casier 5 a-t-il une clé ?'),
('binding','Mira','Leo',
 'Mira and Leo are here. {} took the last badge.|Did Mira take the last badge?',
 'Міра й Лео тут. Останній значок у {}.|Останній значок у Міри?',
 'Mira y Leo están aquí. {} tiene la última insignia.|¿La tiene Mira?',
 'Mira et Leo sont ici. {} a le dernier badge.|Est-ce Mira qui le détient ?'),
('binding','A','B',
 'I gave the red file to team {} and kept the blue file.|Did team A receive the red file?',
 'Я віддав червону папку команді {}, а синю залишив.|Команда A отримала червону папку?',
 'Di la carpeta roja al equipo {} y guardé la azul.|¿Recibió la roja el equipo A?',
 'J’ai donné le dossier rouge à l’équipe {} et gardé le bleu.|L’équipe A a-t-elle reçu le rouge ?'),
('update','4','8',
 'I had 10 stamps and used {}.|Do I have at least 5 left?',
 'Було 10 марок. Використано {}.|Залишилось хоча б 5?',
 'Tenía 10 sellos y usé {}.|¿Me quedan al menos 5?',
 'J’avais 10 timbres et en ai utilisé {}.|En reste-t-il au moins 5 ?'),
('update','B','C',
 'The meeting moved from A to B and finally to {}.|Is it now in B?',
 'Зустріч перенесли з A до B і зрештою до {}.|Вона тепер у B?',
 'La reunión pasó de A a B y finalmente a {}.|¿Es ahora en B?',
 'La réunion est passée de A à B puis à {}.|Est-elle maintenant en B ?'),
('condition','91','73',
 'A score of 80 or more qualifies. Kim scored {}.|Does Kim qualify?',
 'Потрібно не менше 80 балів. У Кім {}.|Кім проходить?',
 'Se necesitan al menos 80 puntos. Kim obtuvo {}.|¿Se clasifica Kim?',
 'Il faut au moins 80 points. Kim en a obtenu {}.|Kim passe-t-elle ?'),
('condition','3','2',
 'A lamp turns on only for odd inputs and always for those. The input is {}.|Is the lamp on?',
 'Лампа світиться тоді й лише тоді, коли число непарне. Введено {}.|Лампа світиться?',
 'La lámpara se enciende solo y siempre con números impares. La entrada es {}.|¿Está encendida?',
 'La lampe s’allume si et seulement si le nombre est impair. On entre {}.|Est-elle allumée ?')]


def cases():
    for idx,(task,a,b,*texts) in enumerate(CASES):
        for lang,text in zip(LANG,texts,strict=True):
            for y,v in ((1,a),(0,b)):
                if idx==6 and lang=='uk':
                    v = 'Міри' if y else 'Лео'
                d,q = text.format(v).split('|')
                yield dict(id=f'{idx}-{lang}-{y}',group=idx,lang=lang,task=task,context=d,question=q,y=y)


def call():
    key = getpass.getpass('TypeSafe key (hidden): ')
    session = requests.Session()
    session.headers['Authorization'] = 'Bearer '+key
    target = ROOT/'jev.jsonl'
    done = {}
    if target.exists():
        for r in map(json.loads,target.read_text().splitlines()):
            done[r['model'],r['id']] = r
    used = sum(r['tokens'] for r in done.values())
    for model in ('jev-1.14.0','jev-1.16.0'):
        for row in cases():
            if (model,row['id']) in done:
                continue
            assert used<1000000
            payload = dict(model=model,state={'context':row['context']},
                           questions={'answer':dict(type='noul',instructions=row['question'])})
            start = perf_counter()
            response = session.post('https://api.typesafe.ai/v1/systemone',json=payload,timeout=40,allow_redirects=False)
            seconds = perf_counter()-start
            if response.status_code!=200:
                raise RuntimeError(f'API status {response.status_code}')
            data = response.json()
            assert data['model']==model
            prob = data['answers']['answer']['noul']
            assert 0<=prob<=1
            r = dict(id=row['id'],model=model,p=prob,tokens=data['usage']['input_tokens'],seconds=seconds)
            used += r['tokens']
            with target.open('a') as f:
                print(json.dumps(r),file=f)
            if row['id'].startswith('0-en') or row['id']=='11-fr-0':
                print(r,flush=True)


if __name__=='__main__':
    call()
