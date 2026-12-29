"""Private, offline three-way report, with all text escaped."""
import html
import json
from pathlib import Path
from experiments.ray101_eval import PRIVATE,CKPT,band

KEYS = ('jev','ray','core101')
NAMES = ('Jev 1.14','Core-10','Core-10.1')
LABEL = dict(yes='Так',no='Ні',maybe='Можливо')
e = html.escape


def build():
    rows = json.loads((PRIVATE/'core101.json').read_text())
    stats = json.loads((CKPT/'yesman.json').read_text())
    page = """<!doctype html><html lang="uk"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Yesman × brizolite · Core-10.1</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1060px;padding:4vw 3vw;background:radial-gradient(ellipse 75% 540px at 85% 0,#261752,transparent),#060616;color:#f6f5ff;font:16px/1.5 system-ui}
small,p,summary{color:#bcb8d8}small{font:13px monospace}h1{font-size:clamp(34px,6vw,68px);letter-spacing:-.06em;line-height:1.04;margin:22px 0}
em,.yes{color:#c7ff31;font-style:normal}.no{color:#ff97af}.maybe{color:#ba9aff}
section,article{background:#100f23;border:1px solid #343050;border-radius:20px;padding:20px;margin:12px 0}
header{background:#080719f5;position:sticky;top:0;padding:12px 0;display:flex;gap:6px;flex-wrap:wrap;align-items:center}
select,input{font:inherit;color:inherit;background:#15132c;border:1px solid #45415c;border-radius:10px;padding:10px;max-width:100%}input{flex:1;min-width:120px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}b{display:block;font-size:clamp(15px,2.4vw,25px)}h3{margin:8px 0 16px}
summary{cursor:pointer;padding:12px 0}article{overflow-wrap:anywhere}table{width:100%;text-align:left;font-size:14px}td{padding:5px 0;border-top:1px solid #343050}
@media(max-width:600px){article,section{padding:12px}select,input{font-size:13px;padding:7px}small{font-size:11px}}
</style><small>✦ BRIZOLITE / PRIVATE EVALUATION</small>
<h1>Yesman × <em>Ray Core-10.1</em></h1>
<p>158 запитів · 61 сценарій · 4 мови. Jev слугує орієнтиром для порівняння. Життєві поради не мають еталонного вердикту.</p>
<section><div class="grid">"""
    for k,name in zip(KEYS,NAMES):
        a = stats[k]
        desc = 'Збережені відповіді' if k=='jev' else f"{a['agree']}/158 збігів із Jev"
        page += f'<div><small>{name}</small><b>{desc}</b>'
        for label in ('yes','maybe','no'):
            page += f'<div class="{label}">{LABEL[label]} · {a["counts"].get(label,0)}</div>'
        page += '</div>'
    page += """</div></section><p>Показана оцінка «так». До 40% — ні, понад 60% — так. Межі належать до «можливо». Відсотки округлено після розподілу. Це оцінки моделей, а не виміряні шанси успіху.</p>
<header><input id="search" placeholder="Знайти питання або ID"><select id="lang"><option value="">Усі мови</option><option>uk</option><option>en</option><option>es</option><option>fr</option></select>
<select id="group"><option value="">Усі набори</option><option>short</option><option>context</option><option>long</option></select>
<select id="change"><option value="">Усі відповіді</option><option value="gain">Новий збіг із Jev</option><option value="loss">Втрачений збіг</option><option value="both">Обидва збіглися</option><option value="none">Обидва відрізняються</option></select><small id="count"></small></header>"""
    for r in sorted(rows,key=lambda x:(x['lang']!='uk',x['set'],x['id'])):
        old,new = [band(r[k])==band(r['jev']) for k in KEYS[1:]]
        change = ('none','gain','loss','both')[2*old+new]
        page += f"""<article data-change="{change}" data-lang="{r['lang']}" data-group="{r['set']}">
<small>{r['id']} / {r['lang']} / {r['set']} {'· абсурд' if r['bad'] else ''}</small>
<h3>{e(r['q'])}</h3><div class="grid">"""
        for k,name in zip(KEYS,NAMES):
            label = band(r[k])
            page += f'<div><small>{name}</small><b class="{label}">{LABEL[label]} · {r[k]:.1%}</b></div>'
        page += f'<div></div></div><details><summary>Ситуація та деталі</summary><p>{e(r["d"]) or "Без ситуації"}</p>'
        if 'bars' in r:
            page += '<table><tr><th>Критерій</th>'+''.join(f'<th>{v}</th>' for v in NAMES)+'</tr>'
            page += '<tr><td>Тема</td>'+''.join(f'<td>{e(r[k])}</td>' for k in ('kind','category','category101'))+'</tr>'
            for key,vals in [('Реальний вибір',[r[k] for k in ('fits','valid','fits101')]),*r['bars'].items()]:
                page += f'<tr><td>{e(key)}</td>'+''.join(f'<td>{v:.1%}</td>' for v in vals)+'</tr>'
            page += '</table><p>Додаткові питання взято з категорії Jev для обох версій Ray.</p>'
        page += f'<small>{e(r["file"])}</small></details></article>'
    page += """<script>
function update(){
 const term=document.querySelector('#search').value.toLowerCase(), filters=Array.from(document.querySelectorAll('select'))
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
    (PRIVATE/'comparison-101.html').write_text(page)


if __name__=='__main__':
    build()
