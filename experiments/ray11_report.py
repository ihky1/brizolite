"""Offline inspection of each question and counterfactual, with model filters."""
import json
from pathlib import Path
from experiments.ray11_holdout import held


def build():
    report = json.loads(Path('checkpoints/ray-v11/holdout.json').read_text())
    scores = {k:v['probabilities'] for k,v in report['arms'].items()}
    payload = json.dumps([list(held()),scores],ensure_ascii=False).replace('</','<\\/')
    html = """<!doctype html><html lang="uk"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Ray Core-11 · Transfer</title>
<style>
*{box-sizing:border-box}body{max-width:1060px;margin:auto;padding:4vw;color:#f8f6ff;background:radial-gradient(ellipse 75% 460px at 85% 0,#2c1a50,transparent),#070616;font:16px/1.5 system-ui}
h1{font-size:clamp(34px,6vw,68px);letter-spacing:-.06em;line-height:1.04;margin:22px 0}
span,small,p{color:#bab6d8}small{font:13px monospace}em,.ok{color:#c7ff31;font-style:normal}.bad{color:#ffa0c4}
article,section{background:#100f23;border:1px solid #343050;border-radius:20px;padding:20px;margin:12px 0}
header{background:#080719fa;position:sticky;top:0;padding:12px 0;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
select{font:inherit;color:inherit;background:#15132c;border:1px solid #45415c;border-radius:10px;padding:10px;max-width:100%}
h3{margin:8px 0 16px}table{width:100%;text-align:right;font-variant-numeric:tabular-nums}td,th{padding:7px;border-bottom:1px solid #282443}td:first-child,th:first-child{text-align:left}
@media(max-width:600px){article,section{padding:10px}td,th,select{font-size:13px;padding:5px}}
</style><small>✦ BRIZOLITE / CORE-11</small><h1>Перенесення <em>правил</em></h1>
<p>160 груп · 640 запитів. Факти змінюються між рядками, запитання між стовпцями.
Група зарахована, коли всі чотири відповіді правильні. Показано оцінку «так» з порогом 50%.
Зелене означає правильне рішення. Крок 0 дає пряму відповідь, кроки 1–3 уточнюють її.</p>
<section id="summary"></section><header><select aria-label="Модель" id="model"></select>
<select aria-label="Тип" id="domain"><option value="">Усі типи</option></select>
<select aria-label="Результат" id="filter"><option value="">Усі групи</option><option value="yes">Усі чотири правильні</option><option value="no">Є помилка</option></select>
<small id="count"></small></header><main></main><script>
const [rows,scores] = DATA
const el=id=>document.getElementById(id)
const nameOf=k=>k==='control'?'Core-10.4':(k.startsWith('full')?'Full':'Partial')+' · крок '+(k.split('-')[1]||3)
const ok=(v,i)=>(v>.5)===[true,false,false,true][i%4]
const all=(k,i)=>scores[k].slice(i*4,i*4+4).every(ok)
let table='<table><tr><th>Модель</th><th>Відповіді /640</th><th>Групи /160</th></tr>'
for(const k in scores){
 el('model').add(new Option(nameOf(k),k))
 table+='<tr><td>'+nameOf(k)+'</td><td>'+scores[k].filter(ok).length+'</td><td>'+rows.filter((_,i)=>all(k,i)).length+'</td></tr>'
}
el('summary').innerHTML=table+'</table>'
el('model').value='full'
for(const d of new Set(rows.map(r=>r[0])))el('domain').add(new Option(d,d))
function update(){
 const k=el('model').value,d=el('domain').value,f=el('filter').value
 let n=0,html=''
 rows.forEach(([domain,g],i)=>{
  if((d&&d!==domain)||(f&&all(k,i)!==(f==='yes')))return
  n++
  html+='<article><small>'+domain+' / '+(i+1)+'</small><h3>A · '+g[0][1]+'<br>B · '+g[1][1]+'</h3><table><tr><th>Факт</th><th>A</th><th>B</th></tr>'
  for(let j=0;j<4;j+=2){
   html+='<tr><td>'+g[j][0]+'</td>'
   for(let a=j;a<j+2;a++){
    let p=scores[k][i*4+a]
    html+='<td class="'+(ok(p,a)?'ok':'bad')+'">'+(100*p).toFixed(1)+'%</td>'
   }
   html+='</tr>'
  }
  html+='</table></article>'
 })
 document.querySelector('main').innerHTML=html
 el('count').textContent=n+' / 160'
}
document.oninput=update
update()
</script></html>"""
    Path('runs/ray11').mkdir(exist_ok=True,parents=True)
    Path('runs/ray11/transfer.html').write_text(html.replace('DATA',payload))


if __name__=='__main__':
    build()
