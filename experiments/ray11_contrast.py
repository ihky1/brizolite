"""Generate fact x question squares. Order is yes/no/no/yes."""
from random import Random

FRAMES = [
    ('Score: {}. Minimum: {}.|Does the player qualify?|Is the score below the minimum?',
     'Результат: {}. Мінімум: {}.|Гравець проходить?|Результат нижчий за мінімум?',
     'Puntos: {}. Mínimo: {}.|¿Se clasifica?|¿Está por debajo del mínimo?',
     'Score : {}. Minimum : {}.|Le joueur est-il qualifié ?|Le score est-il inférieur au minimum ?'),
    ('The parcel weighs {} kg. Maximum {} kg.|Is it overweight?|Is it within the limit?',
     'Посилка важить {} кг. Ліміт {} кг.|Вага перевищує норму?|Вага в межах норми?',
     'Pesa {} kg. Máximo {} kg.|¿Pesa demasiado?|¿Está dentro del límite?',
     'Poids {} kg. Maximum {} kg.|Est-ce trop lourd ?|Est-ce conforme ?'),
    ('I have €{} and need €{}.|Can I afford it?|Am I short of cash?',
     'У мене {} євро, потрібно {}.|Грошей вистачить?|Грошей бракує?',
     'Tengo {} euros y necesito {}.|¿Me alcanza?|¿Me falta dinero?',
     'Je dispose de {} euros et il faut {}.|Puis-je payer ?|Manque-t-il de l’argent ?'),
    ('The bus arrives at {}:00. We leave at {}:00.|Will we leave before it arrives?|Will it arrive before we leave?',
     'Автобус прибуде о {}:00. Виходимо о {}:00.|Ми вийдемо раніше?|Автобус прибуде раніше?',
     'El bus llega a las {}:00. Salimos a las {}:00.|¿Salimos antes?|¿Llega antes el bus?',
     'Le bus arrive à {} h. On sort à {} h.|On sort avant son arrivée ?|Le bus arrive avant notre sortie ?')]
FLAGS = [
    ('The account is {}.|Can I log in?|Is access blocked?|enabled|disabled',
     'Обліковий запис {}.|Я можу увійти?|Доступ заблоковано?|активний|заблокований',
     'La cuenta está {}.|¿Puedo entrar?|¿Está bloqueado el acceso?|activa|bloqueada',
     'Le compte est {}.|Puis-je entrer ?|L’accès est-il bloqué ?|actif|bloqué'),
    ('The shop is {}.|Can I shop here now?|Is it closed?|open|closed',
     'Магазин {}.|Зараз можна купувати?|Він зачинений?|відчинений|зачинений',
     'La tienda está {}.|¿Puedo comprar aquí ahora?|¿Está cerrada?|abierta|cerrada',
     'Le magasin est {}.|Puis-je acheter maintenant ?|Est-il fermé ?|ouvert|fermé')]


def squares(n):
    rng = Random(11)
    for i in range(n):
        k = rng.randrange(4)
        lo,mid,hi = sorted(rng.sample(range(1,24 if k==3 else rng.choice([100,300])),3))
        if i%5:
            d,q,r = rng.choice(FRAMES[k]).split('|')
            facts = [d.format(x,mid) for x in (hi,lo)]
        else:
            d,q,r,a,b = rng.choice(rng.choice(FLAGS)).split('|')
            facts = [d.format(v) for v in (a,b)]
        yield [(f,t) for f in facts for t in (q,r)]
