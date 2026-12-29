"""Generate an offline drill-down on synthetic counterfactuals."""
import json
from html import escape
from pathlib import Path
from experiments.ray103_jev import cases,ROOT

NAMES = {'unified':'Core-10.3','ettin':'Core-10 Ettin','e5':'10.2 E5','dual':'10.2 Dual',
         'jev-1.14.0':'Jev 1.14','jev-1.16.0':'Jev 1.16'}


def build(ckpt=Path("checkpoints/ray-v10.3"), dest=ROOT, names=NAMES, focus="unified", version="10.3"):
    s = json.loads((ckpt/'jev.json').read_text())
    rows = list(cases())
    page = """<!doctype html><html lang="uk"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>brizolite · Ray × Jev</title>
<style>
*{box-sizing:border-box}body{max-width:1020px;padding:4vw;margin:auto;background:radial-gradient(ellipse 75% 520px at 85% 0,#24174e,transparent),#060616;color:#f6f5ff;font:16px/1.5 system-ui}
small,p{color:#bab6d8}small{font:13px monospace}h1{font-size:clamp(34px,6vw,68px);letter-spacing:-.06em;line-height:1.04;margin:22px 0}
em,.ok{color:#c7ff31;font-style:normal}.bad{color:#ff9daf}article,section{background:#100f23;border:1px solid #343050;border-radius:20px;padding:20px;margin:12px 0}
header{background:#080719fa;position:sticky;top:0;padding:12px 0;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
select{font:inherit;color:inherit;background:#15132c;border:1px solid #45415c;border-radius:10px;padding:10px;max-width:100%}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}b{display:block;font-size:clamp(16px,2vw,22px)}h3{margin:8px 0 16px}
table{width:100%;text-align:right;font-variant-numeric:tabular-nums}td,th{padding:7px;border-bottom:1px solid #282443}td:first-child,th:first-child{text-align:left}
@media(max-width:600px){article,section{padding:10px}td,th,select{font-size:13px;padding:6px}}
</style><small>✦ BRIZOLITE / CORE-10.3</small><h1>Ray <em>×</em> Jev</h1>
<p>12 сценаріїв · 4 мови · 48 пар. Відповідь має змінитися, коли змінюється один факт. Для «так» потрібна оцінка понад 50%. Зірочка означає режим довільного критерію замість бінарної класифікації.</p><section>
<table><tr><th>Модель</th><th>Влучань</th><th>Обидві правильні</th><th>Зміна вердикту</th></tr>"""
    result = {}
    for key,name in names.items():
        a = s[key]['scores']
        diff = [u-v for u,v in zip(a[::2],a[1::2])]
        flips = sum((u>.5)!=(v>.5) for u,v in zip(a[::2],a[1::2]))
        result[key] = dict(flips=flips,ordered=sum(d>0 for d in diff),mean_gap=sum(diff)/len(diff))
        mark = '*' if key in ('e5','dual') else ''
        page += f"<tr><td>{name}{mark}</td><td>{s[key]['accuracy']*96:.0f}/96</td><td>{s[key]['paired']*48:.0f}/48</td><td>{flips}/48</td></tr>"
    (ckpt/'direction.json').write_text(json.dumps(result,indent=2))
    page += """</table></section><header><select id="lang"><option value="">Усі мови</option><option>uk</option><option>en</option><option>fr</option><option>es</option></select><select id="task"><option value="">Усі типи</option>"""
    for k in sorted({r['task'] for r in rows}):
        page += f'<option>{k}</option>'
    page += """</select><select id="hit"><option value="">Усі пари</option><option value="0">Помилки Core-10.3</option><option value="1">Правильні пари Core-10.3</option></select><small id="count"></small></header>"""
    for i in sorted(range(0,len(rows),2),key=lambda j:rows[j]['lang']!='uk'):
        a,b = rows[i:i+2]
        p,q = s[focus]['scores'][i:i+2]
        page += f"""<article data-hit="{int(p>.5 and q<=.5)}" data-task="{a['task']}" data-lang="{a['lang']}">
<small>{a['lang']} / {a['task']}</small><h3>{escape(a['question'])}</h3>
<div class="grid"><div><b>A · Так</b>{escape(a['context'])}</div><div><b>B · Ні</b>{escape(b['context'])}</div></div>
<p>Оцінка «так» для кожного варіанта. Зеленим позначено правильні рішення.</p>
<table><tr><th>Модель</th><th>A</th><th>B</th></tr>"""
        for key,name in names.items():
            p,q = s[key]['scores'][i:i+2]
            page += f'<tr><td>{name}</td><td class="{"ok" if p>.5 else "bad"}">{p:.1%}</td><td class="{"ok" if q<=.5 else "bad"}">{q:.1%}</td></tr>'
        page += '</table></article>'
    page += """<script>
function update(){
 const filters=Array.from(document.querySelectorAll('select'))
 let n=0
 for(const a of document.querySelectorAll('article')){
  a.hidden=filters.some(f=>f.value && a.dataset[f.id]!==f.value)
  if(!a.hidden)n++
 }
 document.querySelector('#count').textContent=n+' / 48'
}
document.oninput=update
update()
</script></html>"""
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'comparison.html').write_text(page.replace('CORE-10.3','CORE-'+version)
        .replace('пари Core-10.3','пари Core-'+version).replace('Помилки Core-10.3','Помилки Core-'+version))


if __name__=='__main__':
    build()
