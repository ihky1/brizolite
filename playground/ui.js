const $=id=>document.getElementById(id), names="ABCD", colors={p:"#9857ff",g:"#46ecbb",r:"#ff537e",y:"#ffb842",o:"#fe7843",b:"#ab7642"}
const levels=[
 [["ppp","gg","rr","y"],1,"rank first"],
 [["y","ppp","oo","gg"],3,"finish second"],
 [["rr","y","ggg","pp"],2,"finish fourth"],
 [["gg","rrr","y","pp"],0,"finish first or third"],
 [["yy","p","gg","rrr"],3,"finish third or fourth"],
 [["g","rr","ppp","yy"],0,"rank first"]
]
const records=JSON.parse(localStorage.getItem("playRecords")||"{}")
let ua=localStorage.getItem("playLang")==="uk", index=0, state,target,rule,historyRows=[],data,expanded=false,busy=false,error="",result=null
const t=(en,uk)=>ua?uk:en
const text=(id,v)=>$(id).textContent=v
const label=(id,v)=>{$(id).title=v;$(id).setAttribute("aria-label",v)}
const equal=(a,b)=>a?.join("|")===b.join("|")
const unit=n=>ua?(n===1?"поділку":"поділки"):(n===1?"unit":"units")
function action(a){
 const from=names[a.src],to=names[a.dest]
 return a.src===a.dest?t("Drain "+from+" · "+a.amount,"Злити з "+from+" · "+a.amount):t("Pour ","Перелити ")+from+" → "+to
}
function volume(s,mini=false){
 const fill=[...s].map(c=>'<i class="'+(mini?'':'fluid')+'" style="--c:'+colors[c]+'"></i>').join("")
 return mini?'<div class="tiny">'+fill+'</div>':'<div class="glass" style="--glow:'+(colors[s[0]]||"transparent")+'"><div class="inner">'+fill+'</div><div class="ticks"></div></div>'
}
function mini(s){
 return '<div class="mini">'+s.map((v,i)=>'<div class="column">'+volume(v,true)+'<span class="'+(i===target?'green':'')+'">'+names[i]+' '+v.length+'</span></div>').join("")+'</div>'
}
function changed(){return $("rule").value.trim()!==rule}
function render(){
 document.documentElement.lang=ua?"uk":"en"
 text("lang",ua?"EN":"UA")
 text("live",busy?t("THINKING","ОБЧИСЛЕННЯ"):error?t("OFFLINE","ПОМИЛКА"):t("LOCAL","ЛОКАЛЬНО"))
 drawModes()
 text("help",mode>2?t("Help","Довідка"):t("How to play","Як грати"))
 text("undo",t("↶ Undo","↶ Назад"))
 text("reset",t("Restart","Спочатку"))
 text("custom",t("English rule & Ray details","Правило англійською й деталі Ray"))
 text("how",t("Choose a move below. Prism predicts the result. Ray highlights a likely win. Both can be wrong.","Обери хід під колбами. Prism прогнозує результат. Ray підсвічує хід, який за прогнозом дає перемогу. Обидві моделі можуть помилятися."))
 text("round",t("LEVEL ","РІВЕНЬ ")+String(index+1).padStart(2,"0")+" / 06")
 text("turn",t("MOVE ","ХІД ")+historyRows.length)
 $("progress").innerHTML=levels.map((_,i)=>'<button data-level="'+i+'" aria-label="'+t("Level ","Рівень ")+(i+1)+'" class="'+(i===index?'here ':'')+(records[i]?'done':'')+'">'+(records[i]?'✓':i+1)+'</button>').join("")+ '<small>'+Object.keys(records).length+'/6</small>'
 text("next",t("Next level","Наступний рівень")+" →")
 label("help",$("help").textContent);label("reset",t("Restart level","Почати заново"))
 label("undo",t("Undo move","Скасувати хід"));label("run",t("Analyze goal","Розібрати ціль"))
 label("tl",t("Target vial","Цільова колба"))
 text("gt",t("Change goal","Змінити ціль"));text("tl",t("Target vial","Цільова колба"))
 text("rl",t("Rank by volume · English rule","Місце за об’ємом · правило англійською"))
 text("hint",t("Most liquid ranks first. Ties go to the earlier letter.","Більше рідини — вище місце. За рівності перша літера має перевагу."))
 const plan=busy||changed()?null:data
 const ranks=plan?.allowed||[], vial=names[target]
 const custom=rule!==levels[index][2]||target!==levels[index][1]
 const place=ranks.join(t(" or "," або "))
 text("mission",!place?t("Choose a goal","Обери ціль"):
   place==="1"?t("Make "+vial+" the fullest vial","У "+vial+" має бути найбільше рідини"):
   t("Get "+vial+" to rank "+place+" by volume","Колба "+vial+" має посісти місце "+place+" за об’ємом"))
 text("tip",custom?t("Custom goal · Restart to return to the level.","Власна ціль · «Спочатку» поверне завдання рівня."):
   !index&&!historyRows.length?t("Try Pour C → B below. B will have 2 + 2 = 4 units.","Натисни «Перелити C → B» нижче. У B стане 2 + 2 = 4 поділки."):
   t("The number before / is the volume. # shows rank.","Число перед / показує об’єм. # позначає місце."))

 $("board").innerHTML=state.map((s,i)=>'<button data-target="'+i+'" class="vessel '+(i===target?'active':'')+'" aria-pressed="'+(i===target)+'">'+volume(s)+'<span class="name">'+(i===target?'◎ ':'')+names[i]+'</span><span class="vol">'+s.length+'/4 · #'+(plan?.current.ranks[i]??'–')+'</span></button>').join("")
 $("targets").innerHTML=[...names].map((n,i)=>'<button type="button" data-target="'+i+'" aria-pressed="'+(i===target)+'" class="'+(i===target?'active':'')+'">'+n+'</button>').join("")
 const presets=["rank first","finish second","finish third","finish fourth","finish first or third","finish first or second","finish third or fourth"]
 $("presets").innerHTML=presets.map((q,i)=>'<button type="button" data-rule="'+q+'">'+(ua?["1-ше","2-ге","3-тє","4-те","1 або 3","Топ 2","3 або 4"][i]:["1st","2nd","3rd","4th","1st or 3rd","Top 2","3rd or 4th"][i])+'</button>').join("")
 $("trace").innerHTML=plan?'Ray &nbsp;'+plan.program.map(p=>'<span class="code">'+p+'</span>').join("")+' → '+(plan.allowed?.map(i=>"#"+i).join(" / ")||"∅"):t("Ray · waiting for a goal","Ray · очікую ціль")
 text("ft",t("Choose a move","Обери хід"))
 text("time",plan?'PRISM '+plan.prism.toFixed(1)+' ms   ·   RAY '+plan.ray.toFixed(1)+' ms':'')
 const won=plan?.current.match
 let msg=error|| (busy?t("Running Ray and Prism locally…","Ray і Prism обчислюють локально…"):changed()?t("Press Enter to analyze the new rule.","Натисни Enter, щоб розібрати нове правило."):
 !plan?.allowed?.length?t("Invalid program. Try a preset.","Некоректна програма. Спробуй готову ціль."):
 won&&!historyRows.length?t("Already true. Choose a different goal.","Ціль уже виконано. Обери іншу."):
 won?t("Goal reached!","Ціль досягнуто!"):
 !plan.actions.length?t("No moves left. Undo or reset.","Ходів немає. Скасуй хід або почни заново."):
 plan.best===null?t("No predicted match. Try an intermediate move.","Прогноз не дає збігу. Спробуй проміжний хід."):"")
 const note=$("notice")
 note.replaceChildren()
 if(result||msg){
  const box=document.createElement("div");box.className="verdict"
  const info=document.createElement("div")
  const strong=document.createElement("strong")
  strong.textContent=msg||t("Move complete","Хід виконано")
  if(won)strong.className="green"
  info.append(strong)
  if(won&&records[index]&&rule===levels[index][2]&&target===levels[index][1]){
    const record=document.createElement("p")
    record.textContent=t("Best move count · ","Рекорд ходів · ")+records[index]+(Object.keys(records).length===6?t(" · All chambers cleared!"," · Усі рівні пройдено!"):"")
    info.append(record)
  }
  if(result){
   const p=document.createElement("p")
   p.textContent=action(result.a)+" · "+(result.a.pred?equal(result.a.pred.state,state)?t("Prism predicted correctly","Прогноз Prism збігся"):t("Prism missed. Predicted volumes below.","Prism помилилася. Прогноз нижче."):t("No forecast","Без прогнозу"))
   info.append(p)
  }
  box.append(info)
  if(result?.a.pred&&!equal(result.a.pred.state,state))box.insertAdjacentHTML("beforeend",compareForecast(result.a.pred.state))
  if((won&&historyRows.length)||error){
   const btn=document.createElement("button");btn.className="primary";btn.textContent=error?t("Retry","Повторити"):t("Next →","Далі →");btn.onclick=error?analyze:next;box.append(btn)
  }
  note.append(box)
 }
 const acts=won?[]:plan?.actions||[]
 $("ft").parentElement.hidden=!!won
 const featured=acts.slice(0,3)
 if(!expanded && acts.length>3){
  const alt=acts.find(a=>!a.pred?.match&&a.src===a.dest)
  if(alt&&!featured.includes(alt))featured[2]=alt
 }
 $("cards").innerHTML=(expanded?acts:featured).map(a=>{
  const best=a.id===plan.best
  const badge=best?t("RAY PICK","ВИБІР RAY"):a.pred?.match?t("MATCH","ЗБІГ"):t("OTHER","ІНШЕ")
  return '<article class="card '+(best?'chosen':'')+'"><div class="cardhead"><h3>'+action(a)+'</h3><span class="badge">'+badge+'</span></div>'+
  (a.pred?mini(a.pred.state):'<div class="mini">—</div>')+'<p>'+names[target]+' → '+(a.pred?'#'+a.pred.ranks[target]:t("Unknown","Невідомо"))+' · '+a.amount+' '+unit(a.amount)+'</p><button data-move="'+a.id+'" class="'+(best?'primary':'')+'">'+action(a)+' ↗</button></article>'
 }).join("")
 $("more").hidden=acts.length<=3
 text("more",expanded?t("Show fewer ↑","Згорнути ↑"):t("All moves","Усі ходи")+" ("+acts.length+") ↓")
 $("history").innerHTML=historyRows.slice().reverse().map((h,i)=>'<p>'+(historyRows.length-i)+' · '+action(h.a)+' · '+(h.exact?'✓ Prism':t('Forecast missed','Прогноз не збігся'))+' · '+names[h.target]+' → #'+h.rank+'</p>').join("")
 document.querySelectorAll("#labMode button,#labMode input").forEach(el=>el.disabled=busy)
 $("undo").disabled=busy||!historyRows.length
}
async function request(extra={}){
 const response=await fetch("/game",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({state,target,rule,...extra}),signal:AbortSignal.timeout(60000)})
 const json=await response.json()
 if(!response.ok)throw Error(json.error)
 return json
}
async function analyze(){
 if(busy)return
 busy=true;data=null;error="";expanded=false;render()
 try{data=await request()}catch(e){error=e.message}finally{busy=false;render()}
}
async function play(id){
 if(busy||changed())return
 const a=data.actions.find(a=>a.id===id)
 busy=true;render()
 try{
  const actual=await request({move:id})
  result={a,state,target,rule,rank:actual.ranks[target],exact:equal(a.pred?.state,actual.state)}
  historyRows.push(result);state=actual.state
  if(actual.match&&rule===levels[index][2]&&target===levels[index][1]){
    records[index]=Math.min(records[index]||Infinity,historyRows.length)
    localStorage.setItem("playRecords",JSON.stringify(records))
  }
  $("board").classList.add("moving")
  setTimeout(()=>$("board").classList.remove("moving"),500)
 }catch(e){error=e.message;busy=false;render();return}
 busy=false;analyze();$("board").scrollIntoView({behavior:"smooth",block:"center"})
}
function load(){
 ;[state,target,rule]=levels[index];historyRows=[];result=null;$("rule").value=rule;analyze()
}
function next(){index=(index+1)%levels.length;load()}
$("next").onclick=next;$("reset").onclick=load
$("undo").onclick=()=>{
 const h=historyRows.pop();state=h.state;target=h.target;rule=h.rule;result=null;$("rule").value=rule;analyze()
}
$("lang").onclick=()=>{ua=!ua;localStorage.setItem("playLang",ua?"uk":"en");render()}
$("more").onclick=()=>{expanded=!expanded;render()}
$("goal").onsubmit=e=>{e.preventDefault();if(!$("rule").value.trim())return;rule=$("rule").value.trim()
 $("rule").value=rule;result=null;analyze()}
$("rule").oninput=()=>{result=null;render()}
document.addEventListener("click",e=>{
 const b=e.target.closest("button");if(!b||busy)return
 const d=b.dataset
 if(d.level!==undefined){index=Number(d.level);load()}
 if(d.move!==undefined)play(Number(d.move))
 if(d.target!==undefined){target=Number(d.target);result=null;if(changed())render();else analyze()}
 if(d.rule){$("rule").value=d.rule;$("goal").requestSubmit()}
})
function compareForecast(pred){
 return '<div class="comparison">'+[pred,state].map((s,i)=>'<div><small>'+(i?t("ACTUAL","РЕЗУЛЬТАТ"):t("PRISM FORECAST","ПРОГНОЗ PRISM"))+'</small>'+mini(s)+'</div>').join("")+'</div>'
}

let mode=0, pending=false, failure=false, sample=0, probe=null, report=[]
const races=[
 ["rank first",1,[3,1,4,2]],["finish second",2,[2,4,1,3]],
 ["finish fourth",4,[1,3,2,4]],["finish third",3,[4,2,3,1]],["finish first",1,[2,4,3,1]]
]
const clues=[
 ["Mia has the red key. Leo has the blue key.","Does Mia have the red key?",true,"Mia has the red key."],
 ["The door is closed. The window is open.","Is the door open?",false,"The door is closed."],
 ["Leo left the cafe before Mia arrived.","Was Leo still there when Mia arrived?",false,"Leo left before Mia arrived."],
 ["Ava saw the thief, but Ben did not.","Did Ava see the thief?",true,"Ava saw the thief."],
 ["The note was in the drawer, not in the safe.","Was the note in the safe?",false,"The note was in the drawer."]
]
const examples=[
 ["Sentiment","Настрій","Is this review positive?",["The room was spotless and the staff made us feel at home."],true],
 ["Intent","Намір","Does the customer want a refund?",["Please do not refund me. Send me a replacement instead."],false],
 ["Facts","Факти","Is the shop open on Sunday?",["We are open Monday to Saturday. The shop is closed on Sundays."],false],
 ["Search","Пошук","How can I change my password?",["Invoices are available under Billing.","Open Security, select Change password and confirm by email.","To update your email address, open Profile."],1]
]
const rules=[["rank first",[1]],["finish second",[2]],["finish first or third",[1,3]],["finish first",[1]]]
const newGame=()=>({round:0,human:0,ray:0,result:null})
const games={1:newGame(),2:newGame()}
const escapeHtml=s=>s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;")
const yesNo=v=>v?t("Yes","Так"):t("No","Ні")
const timeLabel=ms=>ms.toFixed(1)+t(" ms"," мс")
const button=(attr,title,cls="")=>'<button '+attr+' class="'+cls+'" '+(pending?'disabled':'')+'>'+title+'</button>'
const copy=(title,body)=>'<h2>'+title+'</h2><p>'+body+'</p>'
const runner=["Nova","Echo","Vega","Orion"]
const fields=examples.map(x=>[x[2],...x[3]])
function drawModes(){
 text("help",mode>2?t("Help","Довідка"):t("How to play","Як грати"));label("help",$("help").textContent)
 const titles=ua?["Колби","Перегони","Детектив","Свій текст","Перевірка","Фрази"]:["Vials","Race","Detective","Your text","Checkup","Phrases"]
 $("modes").innerHTML=titles.map((n,i)=>'<button data-mode="'+i+'" aria-pressed="'+(mode===i)+'">'+n+'</button>').join("")
 $("labMode").hidden=mode!==0
 $("simple").hidden=!mode
 for(const b of $("presets").children)b.setAttribute("aria-pressed",b.dataset.rule===rule)
 if(!mode)return
 const content=mode<=2?duel():mode===3?workbench():mode===4?checkup():phrases()
 $("simple").innerHTML=content+'<div role="status">'+(pending?t("Running locally…","Модель обчислює…"):failure?t("Could not run the model. Check local weights and retry.","Не вдалося запустити модель. Перевір локальні ваги та повтори спробу."):"")+'</div>'
}
function duel(){
 const race=mode===1,g=games[mode],i=g.round,r=g.result
 const [ruleText,place,order]=races[i], [story,question,truth,reason]=clues[i]
 const intro=race?copy(t("Who won the ticket?","Хто отримає квиток?"),t("Choose the racer in the requested place. Ray reads the English rule. The game maps its answer to the finish order.","Обери учасника на вказаному місці. Ray читає англійську умову. Гра зіставляє відповідь із порядком фінішу.")):
 copy(t("Check the witness","Перевір свідка"),t("Read the clue and answer yes or no. Ray gets the same English text. You each earn a point for a correct answer.","Прочитай підказку й відповідай так або ні. Ray отримує той самий англійський текст. За правильну відповідь кожен отримує бал."))
 const prompt=race?'<div class="prompt">'+ruleText+' · '+t("Place ","Місце ")+place+'</div>':'<div class="prompt">'+story+'<strong>'+question+'</strong></div>'
 const expected=race?order.indexOf(place):truth
 const options=race?runner:[true,false]
 const choices=options.map((name,j)=>{
  const value=race?j:name
  const cls=r?(expected===value?"right":r.pick===value?"wrong":""):""
  const title=race?'<b>'+name+'</b><span class="track"><i style="width:'+(108-order[j]*16)+'%;--c:'+Object.values(colors)[j]+'"></i></span><b>#'+order[j]+'</b>':yesNo(value)
  return button('data-pick="'+j+'" '+(r?'disabled':''),title,cls)
 }).join("")
 const show=x=>x===null?t("No single pick","Немає однозначного вибору"):race?runner[x]:yesNo(x)
 return '<div class="scoreline"><small>RAY '+(race?'v9.3':'v8.3')+' · '+(i+1)+'/5</small><b>'+t("You","Ти")+' '+g.human+'　·　Ray '+g.ray+'</b></div>'+intro+prompt+
 '<div class="'+(race?'lanes':'binary')+'">'+choices+'</div>'+
 (r?'<div class="feedback" role="status">'+t("You","Ти")+' · '+show(r.pick)+'　 Ray · '+show(r.ai)+'　 '+timeLabel(r.ms)+'<strong>'+t("Answer","Відповідь")+' · '+show(expected)+'</strong>'+(race?'':reason)+
 (i===4?'<h3>'+ (g.human===g.ray?t("Draw","Нічия"):g.human>g.ray?t("You win","Твоя перемога"):t("Ray wins","Перемога Ray"))+'</h3>':'')+'</div>'+
 button('id="advance"',i===4?t("Play again","Ще раз"):t("Next →","Далі →"),"primary"):"")
}
function workbench(){
 const search=sample===3
 const labels=[t("Question","Питання"),... (search?["A","B","C"]:[t("Text","Текст")])]
 const inputs=fields[sample].map((v,i)=>'<label>'+labels[i]+'<textarea '+(pending?"disabled":"")+' required data-field="'+i+'" rows="'+(i?2:1)+'" maxlength="'+(i?300:120)+'">'+escapeHtml(v)+'</textarea></label>').join("")
 let output=t("Run Ray to see its choice and response time.","Запусти Ray, щоб побачити вибір і час відповіді.")
 if(probe){
  const values=search?probe.scores:[probe.scores[0],1-probe.scores[0]]
  const best=values.indexOf(Math.max(...values))
  const matches=equal(fields[sample],[examples[sample][2],...examples[sample][3]])
  const names=search?["A","B","C"]:[yesNo(true),yesNo(false)]
  output='<h2 class="green">'+names[best]+'</h2><p>'+timeLabel(probe.ms)+(matches?' · '+t("Expected ","Очікуємо ")+(search?names[examples[sample][4]]:yesNo(examples[sample][4])):'')+'</p>'+
   values.map((p,i)=>'<div class="meter">'+names[i]+' · '+(p*100).toFixed(1)+'%<div><i style="width:'+p*100+'%"></i></div></div>').join("")+
   '<p>'+t("Model scores, not measured accuracy. Search scores are independent.","Це оцінки моделі. Вони не показують точність. У пошуку кожен уривок оцінюється окремо.")+'</p>'
 }
 return '<small>RAY v8.3 · 17M</small>'+copy(t("Try your own text","Перевір свій текст"),t("Edit the English question and text. Ask a yes/no question or find the most relevant passage.","Редагуй текст і питання англійською. Постав питання з відповіддю так або ні чи знайди найдоречніший уривок."))+
 '<div class="samples">'+examples.map((x,j)=>button('data-example="'+j+'" aria-pressed="'+(sample===j)+'"',x[ua?1:0])).join("")+'</div><div class="workspace"><form id="ask">'+inputs+'<div>'+button('type="submit"',t("Run Ray →","Запустити Ray →"),"primary")+button('type="button" id="restore"',t("Reset","Скинути"))+'</div></form><aside aria-live="polite">'+output+'</aside></div>'
}
const pair=["rank first","finish first"]
let comparison=null
function phrases(){
 const inputs=pair.map((q,i)=>'<label>'+t("Phrase ","Фраза ")+(i+1)+'<textarea required maxlength="120" data-phrase="'+i+'" rows="2" '+(pending?'disabled':'')+'>'+escapeHtml(q)+'</textarea></label>').join("")
 const result=comparison?Object.entries(comparison).map(([v,rows])=>{
  const same=equal(rows[0].places,rows[1].places)
  return '<section><strong>Ray v'+v+'</strong>'+rows.map(({places,program},i)=>'<p>'+(i+1)+' → '+(places.join(", ")||"∅")+'<br><small>'+program.join(" ")+'</small></p>').join("")+
   '<b class="'+(same?'green':'')+'">'+(same?t("Same places","Однакові місця"):t("Different places","Різні місця"))+'</b></section>'
 }).join(""):t("Compare both versions on your own phrases.","Порівняй обидві версії на своїх формулюваннях.")
 return copy(t("Same rule, different words?","Одне правило різними словами?"),t("Enter two English rules for four places. ∅ means no place matched. Agreement alone does not guarantee correctness.","Введи два англійські правила для чотирьох місць. ∅ означає, що жодне місце не підходить. Однакові відповіді теж можуть бути хибними."))+
 '<div class="workspace"><form id="pair">'+inputs+button('type="submit"',t("Compare","Порівняти"),"primary")+'</form><aside aria-live="polite">'+result+'</aside></div>'
}
function checkup(){
 const hits=report.filter(x=>x.ok).length
 const rows=[...examples,...rules].map((x,i)=>{
  const r=report[i], expected=i<4?(i===3?"ABC"[x[4]]:yesNo(x[4])):x[1].join(", ")
  return '<div class="check"><b>'+(i<4?x[ua?1:0]:x[0])+'</b><span>'+t("Expected ","Очікуємо ")+expected+'</span><span class="'+(r?.ok?"green":"")+'">'+(r?(r.ok?'✓ ':'✕ ')+'Ray · '+(typeof r.answer==="boolean"?yesNo(r.answer):r.answer||'∅')+' · '+timeLabel(r.ms):'—')+'</span></div>'
 }).join("")
 return copy(t("What can Ray do?","Що вміє Ray?"),t("Four original text examples with v8.3 and four rules with v9.3. Times exclude model loading. This small demo cannot estimate general accuracy. ∅ means no accepted place.","Чотири початкові приклади зі «Свого тексту» для v8.3 і чотири правила для v9.3. Час без завантаження ваг. Ці приклади не вимірюють загальну точність. ∅ означає, що жодне місце не підійшло."))+
 button('id="check"',t("Run 8 checks","Запустити 8 перевірок"),"primary")+
 (report.length?'<h3>'+t("Correct ","Правильно ")+hits+'/'+report.length+' · '+t("Average ","У середньому ")+timeLabel(report.reduce((a,x)=>a+x.ms,0)/report.length)+'</h3>':'')+rows
}
async function decide(question,...docs){
 const task=docs.length===0?"rank":docs.length===1?"classification":"ranking"
 const res=await fetch("/decide",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({task,question,docs}),signal:AbortSignal.timeout(60000)})
 if(!res.ok)throw Error()
 return res.json()
}
async function run(fn){
 if(pending)return
 pending=true;failure=false;drawModes()
 try{await fn()}catch{failure=true}finally{pending=false;drawModes()}
}
async function checkModels(){
 report=[]
 for(const [, ,question,docs,expected] of examples){
  const {ms,scores}=await decide(question,...docs)
  const value=docs.length===1?scores[0]>=.5:scores.indexOf(Math.max(...scores))
  report.push({ms,ok:value===expected,answer:docs.length===1?value:"ABC"[value]})
  drawModes()
 }
 for(const [phrase,expected] of rules){
  const {ms,places}=await decide(phrase)
  report.push({ms,ok:equal(places,expected),answer:places.join(", ")})
  drawModes()
 }
}
async function compete(gameMode,j){
 const g=games[gameMode],i=g.round
 if(g.result)return
 let ai,pick,expected,response
 if(gameMode===1){
  const [phrase,place,order]=races[i]
  response=await decide(phrase)
  ai=response.places.length===1?order.indexOf(response.places[0]):null
  pick=j;expected=order.indexOf(place)
 }else{
  const [story,question,truth]=clues[i]
  response=await decide(question,story)
  ai=response.scores[0]>=.5;pick=j===0;expected=truth
 }
 g.human+=Number(pick===expected)
 g.ray+=Number(ai===expected)
 g.result={ai,pick,ms:response.ms}
}
$("modes").onclick=e=>{
 if(e.target.dataset.mode!==undefined){mode=+e.target.dataset.mode;failure=false;drawModes()}
}
$("simple").oninput=e=>{
 if(e.target.dataset.phrase!==undefined){
  pair[e.target.dataset.phrase]=e.target.value
  comparison=null
  $("simple").querySelector("aside").textContent=t("Compare again","Порівняй ще раз")
  return
 }
 const i=e.target.dataset.field
 if(i===undefined)return
 fields[sample][i]=e.target.value
 e.target.setCustomValidity(e.target.value.trim()?"":t("Enter text","Введи текст"))
 probe=null
 $("simple").querySelector("aside").textContent=t("Run again to update the result.","Запусти знову, щоб оновити результат.")
}
$("simple").onsubmit=e=>{
 e.preventDefault()
 if(e.target.id==="pair")return run(async()=>{
  const response=await fetch("/decide",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({task:"compare",question:pair[0],other:pair[1]}),signal:AbortSignal.timeout(60000)})
  if(!response.ok)throw Error()
  comparison=await response.json()
 })
 const values=fields[sample].slice()
 run(async()=>{probe=await decide(...values)})
}
$("simple").onclick=e=>{
 const b=e.target.closest("button")
 if(!b||pending)return
 if(b.dataset.pick!==undefined)return run(()=>compete(mode,+b.dataset.pick))
 if(b.id==="check")return run(checkModels)
 if(b.id==="advance"){
  const g=games[mode]
  if(++g.round>=5)games[mode]=newGame()
  else g.result=null
 }else if(b.dataset.example!==undefined||b.id==="restore"){
  if(b.id==="restore")fields[sample]=[examples[sample][2],...examples[sample][3]]
  else sample=+b.dataset.example
  probe=null
 }else return
 failure=false;drawModes()
}
$("help").onclick=()=>{
 $("guideBody").innerHTML=mode?'<h2>'+$("simple").querySelector("h2").textContent+'</h2><p>'+$("simple").querySelector("p").textContent+'</p>':t(
 "<h2>How to play</h2><p>1. Keep the starting goal to clear a level. On level one, B needs the most liquid. Try pouring C into B. B gets 4 units, beating A with 3.</p><p>2. Each vial holds 4 units. #1 means most liquid. Colors do not matter. Earlier letters win ties.</p><p>3. Pick a move below the board. Pour moves all 1 or 2 units into a vial with enough room. Drain removes the stated amount. Check the real result against Prism’s preview. Undo to try again.</p><p>For a custom goal pick a letter and rank. Ray interprets your rule and checks Prism’s predictions. Inspect the accepted ranks under English rule. Restart restores the level.</p>",
 "<h2>Як грати</h2><p>1. Для проходження рівня залиш початкову ціль. На першому рівні в B має бути найбільше рідини. Перелий C у B. Тоді в B буде 4 поділки, а в A лише 3.</p><p>2. Колба вміщує 4 поділки. #1 означає найбільший об’єм. Колір не впливає на результат. За рівності вище місце має перша за абеткою літера.</p><p>3. Обери хід під полем. Перелити можна весь вміст колби з 1–2 поділками, якщо він поміститься в іншу. Злив видаляє вказану кількість. Порівняй прогноз Prism з результатом. «Назад» скасує хід.</p><p>Для власної цілі обери літеру та місце. Ray розбирає правило й перевіряє прогнози Prism. Розпізнані місця видно в деталях Ray. «Спочатку» повертає завдання рівня.</p>")
 $("guide").showModal()
}
$("close").onclick=()=>$("guide").close()
load()
