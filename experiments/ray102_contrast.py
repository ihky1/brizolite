"""Small hand-written transfer check. Never packaged with the trainer."""
import json
import torch
from experiments.ray_v102 import CKPT,Decision,ARMS,JUDGE
from experiments.ray_v101 import Judgment

PAIRS = [
    ('Should I submit my contest entry today?', 'Today is May 5 and entries close May {}.', '6','4'),
    ('Should I use this voucher for lunch?', 'Today is Friday. It is valid only on {}.', 'Fridays','Mondays'),
    ('Should I take the ferry to arrive before noon?', 'The crossing ends at {}.', '11 am','1 pm'),
    ('Should I book this venue for our rehearsal?', 'We have 18 players. The occupancy limit is {}.', '25','12'),
    ('Чи скористатися шафкою для валізи?', 'Валіза завширшки 45 см. Ширина шафки {} см.', '55','35'),
    ('Чи записуватися на іспит?', 'Я можу прийти лише вранці. Іспит о {}.', '09:00','18:00'),
    ('Чи варто подавати заявку на грант?', 'Грант лише для студентів. Я {}.', 'студент','випускник'),
    ('Чи варто орендувати цю залу?', 'Потрібна тиша. У сусідній залі буде {}.', 'сеанс медитації','рок-концерт'),
    ('¿Debería inscribirme en este torneo?', 'Admiten menores de 18 años. Tengo {} años.', '16','22'),
    ('¿Me sirve este tren para llegar antes de las diez?', 'Llega a las {}.', 'nueve','once'),
    ('¿Debería reservar esta habitación?', 'Viajo con dos perros. El hotel {} animales.', 'acepta','prohíbe'),
    ('¿Debería pagar la entrada con este cupón?', 'Hoy es martes y el cupón solo sirve el {}.', 'martes','jueves'),
    ('Dois-je choisir cette salle pour la réunion ?', 'Nous sommes huit. Il y a {} places.', 'dix','cinq'),
    ('Dois-je utiliser ce billet demain ?', 'Demain, ce billet sera {}.', 'valable','périmé'),
    ('Dois-je choisir cet atelier ?', 'Je parle seulement français. Le cours est en {}.', 'français','italien'),
    ('Dois-je réserver ce trajet ?', 'Je dois arriver avant midi. Le départ est à {} pour une heure de route.', '9 h','13 h')]

PROBES = [
    ('Should I take this bus to be on time?', 'My appointment is at noon.','The bus is due at 11:58, with frequent delays of several minutes. My appointment is at noon.'),
    ('Чи встигну забрати посилку?', 'Я буду там о шостій.', 'Я буду там близько шостої, коли відділення зачиняється.'),
    ('¿Me alcanzará para la cena?', 'Tengo veinte euros.', 'Tengo veinte euros y la cuenta suele ser de entre quince y veinticinco.'),
    ('Puis-je finir avant vendredi ?', 'Je commence lundi.', 'Je commence lundi et le travail prend entre trois et six jours.')]


def run():
    torch.set_num_threads(3)
    report = {}
    for key in ('core101',*ARMS):
        net = Judgment().load() if key=='core101' else Decision(key).load()
        p = torch.tensor(net.rate([(JUDGE,q,d.format(v)) for q,d,a,b in PAIRS for v in (a,b)])).reshape(-1,2)
        report[key] = dict(scores=p.tolist(),ordered=int((p[:,0]>p[:,1]).sum()),
                           both=int(((p[:,0]>.6)&(p[:,1]<.4)).sum()))
        if key!='core101':
            u = net.distribution([(JUDGE,q,s) for q,a,b in PROBES for s in (a,b)])
            report[key].update(uncertainty=u.tolist(),correct=int((u.argmax(1)==torch.tensor([2,3]*4)).sum()))
    (CKPT/'contrast.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    run()
