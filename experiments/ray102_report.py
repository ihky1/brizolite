"""Private, offline encoder comparison."""
import json
from html import escape
from experiments.ray101_eval import PRIVATE,band
from experiments.ray_v102 import CKPT

MODELS = {'jev':'Jev 1.14','core101':'Core-10.1','e5':'10.2 · E5','dual':'10.2 · E5 + Ettin'}
LABEL = {'yes':'Так','no':'Ні','maybe':'Можливо'}


def build():
    rows = json.loads((PRIVATE/'core102.json').read_text())
    stats = json.loads((CKPT/'yesman.json').read_text())
    page = """<!doctype html><html lang="uk"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>brizolite · Core-10.2</title><style>
*{box-sizing:border-box}body{max-width:1080px;padding:4vw;margin:auto;background:radial-gradient(ellipse 75% 520px at 85% 0,#23164e,transparent),#060616;color:#f6f5ff;font:16px/1.5 system-ui}
small,p,summary{color:#bab6d8}small{font:13px monospace}h1{font-size:clamp(34px,6vw,68px);letter-spacing:-.06em;line-height:1.04;margin:22px 0}
em,.yes{color:#c7ff31;font-style:normal}.no{color:#ffa3b9}.maybe{color:#ba9aff}
section,article{background:#100f23;border:1px solid #343050;border-radius:20px;padding:20px;margin:12px 0}
header{background:#080719fa;position:sticky;top:0;padding:12px 0;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
select,input{font:inherit;color:inherit;background:#15132c;border:1px solid #45415c;border-radius:10px;padding:10px;max-width:100%}input{flex:1;min-width:120px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}b{display:block;font-size:clamp(16px,2vw,22px)}h3{margin:8px 0 16px}
summary{cursor:pointer;padding:12px 0}article{overflow-wrap:anywhere}
@media(max-width:740px){.grid{grid-template-columns:repeat(2,1fr)}article,section{padding:14px}select,input{font-size:14px;padding:8px}}
</style><small>✦ BRIZOLITE / LOCAL · YESMAN</small><h1>Ray <em>Core-10.2</em></h1>
<p>158 запитів · 61 сценарій. Порівняй два енкодери з одним. Збіг із Jev не означає правильність життєвої поради.</p>
<section class="grid">"""
    for key,name in MODELS.items():
        s = stats[key]
        desc = 'Орієнтир' if key=='jev' else f"{s['agree']}/158 збігів"
        page += f'<div><small>{name}</small><b>{desc}</b>'
        for k,v in LABEL.items():
            page += f'<div class="{k}">{v} · {s["counts"].get(k,0)}</div>'
        page += '</div>'
    page += """</section><p>Оцінка «так» понад 60% дає «так», нижче 40% — «ні». Для 10.2 додаємо половину ваги двох видів невизначеності. У деталях можна переглянути всі чотири складові.</p>
<header><input id="q" placeholder="Знайти питання або ID"><select id="lang"><option value="">Усі мови</option><option>uk</option><option>en</option><option>fr</option><option>es</option></select>
<select id="change"><option value="">Усі рішення</option><option value="1">Ettin змінив вердикт</option><option value="0">Однакові вердикти</option></select><small id="count"></small></header>"""
    for r in sorted(rows,key=lambda x:(x['lang']!='uk',-abs(x['dual']-x['e5']))):
        diff = band(r['dual'])!=band(r['e5'])
        page += f"""<article data-change="{int(diff)}" data-lang="{r['lang']}"><small>{r['id']} / {r['lang']} / {r['set']}</small>
<h3>{escape(r['q'])}</h3><div class="grid">"""
        for k,name in MODELS.items():
            label = band(r[k])
            page += f'<div><small>{name}</small><b class="{label}">{LABEL[label]} · {r[k]:.1%}</b></div>'
        page += f'</div><details><summary>Ситуація та складові</summary><p>{escape(r["d"]) or "Без ситуації"}</p>'
        for k in ('e5','dual'):
            page += '<strong>'+MODELS[k]+'</strong><div class="grid">'
            for label,v in zip(('Так','Ні','Бракує факту','Невизначеність'),r['dist_'+k]):
                page += f'<div><small>{label}</small><b>{v:.1%}</b></div>'
            page += '</div>'
        page += '</details></article>'
    page += """<script>
function update(){
 const term=document.querySelector('#q').value.toLowerCase(),filters=Array.from(document.querySelectorAll('select'))
 let n=0
 for(const a of document.querySelectorAll('article')){
  a.hidden=filters.some(f=>f.value && a.dataset[f.id]!==f.value)||!a.textContent.toLowerCase().includes(term)
  if(!a.hidden)n++
 }
 document.querySelector('#count').textContent=n+' / 158'
}
document.oninput=update
update()
</script></html>"""
    (PRIVATE/'comparison-102.html').write_text(page)


if __name__=='__main__':
    build()
