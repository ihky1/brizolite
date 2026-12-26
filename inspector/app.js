const $ = id => document.getElementById(id)
const node = (tag,text,cls='') => {
  const el=document.createElement(tag)
  el.textContent=text
  el.className=cls
  return el
}
function buttons(id,items,selected,action){
  $(id).replaceChildren(...items.map((s,i)=>{
    const el=node('button',s,i===selected?'on':'')
    el.onclick=()=>action(i)
    return el
  }))
}
function choices(id,items,index=0){
  $(id).replaceChildren(...items.map(s=>new Option(s,s)))
  $(id).selectedIndex=index
}
const examples=[
  ['Please do not refund me. Send me a replacement.','Does the author ask for a refund?','Yes|No','noul'],
  ['No refund, please. Send me a replacement.','Does the author ask for a refund?','Yes|No','noul'],
  ['I lost my card yesterday. Can you block it?','What is the customer reporting?','Lost card|Failed transfer|Delayed refund','choice'],
  ['The service was wonderful, but the food was cold.','How does the author feel about the food?','Negative|Neutral|Positive','score'],
  ['The red light is on. The orange light is off. The blue light is off. The pink light is on.',
   'Are both the red light and the blue light on?','Yes|No','noul'],
  ['The red light is on. The orange light is off. The blue light is off. The pink light is on.',
   'Is at least one of the two lights (red, blue) on?','Yes|No','noul'],
  ['The payment is approved. The refund is declined. The transfer is approved. The deposit is declined.',
   'Is this true? exactly one of the two (payment, refund) is approved.','Yes|No','noul'],
  ['The payment is approved. The refund is declined. The transfer is approved. The deposit is declined.',
   'Is this true? if the payment is approved, then the refund is approved.','Yes|No','noul'],
  ['The bridge is open. The path is closed. The tunnel is closed. The road is open.',
   'Is this true? the tunnel is open.','Yes|No','noul'],
  ["I asked about the bus and was told it's late. The train is on time.",
   'Have I understood correctly that the train is late?','Yes|No','noul'],
  ['Scores: Nora 3, Ezra 6, Zane 8, Luis 4','Do Nora and Luis together outscore Zane?','Yes|No','noul']
]
const inputs=['state','question','options','type']
function preset(){
  inputs.forEach((id,i)=>$(id).value=examples[$('example').selectedIndex][i])
  answers=$('options').value.split('|')
  $('options').value=''
  renderTags()
}
const pct=p=>(100*p).toFixed(2)+'%'
let rows=[],request,side=0,path=0,token=0,layer=7,epoch=0,probe=0
function clear(){
  epoch++;probe++
  $('detail').hidden=true
  $('run').disabled=false
  for(const id of ['out0','out1']) $(id).replaceChildren()
  $('status').textContent=t('Inputs changed. Run a comparison to update results.','Вхід змінився. Запустіть порівняння.')
}
async function predict(payload){
  const res=await fetch('/inspect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})
  const data=await res.json()
  if(!res.ok){
    if(lang==='uk')throw Error(data.error)
    const length=data.error.match(/має (\d+) токенів/)
    throw Error(length ? payload.model+' · '+length[1]+' tokens. Limit 128.' : 'Check the text, question and answers, then try again.')
  }
  return data
}
function bars(row){
  const box=node('div','')
  row.probs.forEach((p,i)=>{
    const line=node('div','','line')
    line.append(node('span',request.options[i]),node('span','logit '+row.logits[i].toFixed(3)+'  ·  '+pct(p),'mono'))
    const track=node('div','','track'),fill=node('div','')
    fill.style.width=pct(p)
    track.append(fill)
    box.append(line,track)
  })
  return box
}
async function run(){
  if(!addTag())return
  if(answers.length<2)return warn(t('Add at least two answers.','Додайте щонайменше два варіанти.'))
  clear()
  const version=epoch
  request={state:$('state').value,question:$('question').value,type:$('type').value,
    options:[...answers],models:[$('m0').value,$('m1').value]}
  $('status').textContent=t('Computing predictions and vectors…','Ettin обчислює прогнози та вектори…')
  $('run').disabled=true
  try{
    const results=await Promise.all(request.models.map(model=>predict({...request,model})))
    if(version!==epoch)return
    rows=results
    renderResults()
  }catch(e){if(version===epoch)$('status').textContent=e.message}
  finally{if(version===epoch)$('run').disabled=false}
}
function focusSide(i){
  side=i
  const r=rows[i]
  const depth=r.paths[0].attention.length,heads=r.paths[0].attention[0].length,width=r.paths[0].vectors[0][0].length
  if(layer>depth+1)layer=depth
  choices('head',Array.from({length:heads},(_,j)=>t('Head ','Голова ')+(j+1)),Math.max(0,Math.min(heads-1,$('head').selectedIndex)))
  document.querySelector('footer').textContent='brizolite Nano · Ettin Encoder · '+depth+t(' layers · ',' шарів · ')+heads+t(' heads · ',' голів · ')+width+t(' dimensions',' вимірів')
  buttons('tabs',['A','B'],i,focusSide)
  $('focus').textContent=request.models[i]
  $('method').textContent={
    joint:t('Joint combines the text, question and one answer per block. Tokens interact from the first layer.','Joint об’єднує текст, питання й один варіант у кожному блоці. Токени взаємодіють від першого шару.'),
    reader:t('Reader encodes the text separately. Two queries per answer read the text tokens through cross-attention.','Reader кодує текст окремо. Два запити кожного варіанта читають токени тексту через перехресну увагу.'),
    pooled:t('Pooled averages vectors for the text and each answer separately, then compares them.','Pooled усереднює вектори тексту й кожного варіанта окремо, потім порівнює їх.')
  }[r.kind]
  choices('path',r.kind==='joint'?request.options.map(s=>t('Text + question + ','Текст + питання + ')+s):[t('Text','Текст'),...request.options.map(s=>t('Question + ','Питання + ')+s)])
  $('formula').textContent={
    joint:t('First token + mean vector → '+(width*2)+' dimensions → 352 → one logit.','Перший токен + середній вектор → '+(width*2)+' чисел → 352 → одна оцінка.'),
    reader:t('Two queries → two scores → their difference gives the logit.','Два запити → дві оцінки → їхня різниця дає оцінку кандидата.'),
    pooled:t('Two mean vectors, their product and absolute difference → 1024 dimensions → 176 → one logit.','Два середні вектори, їхній добуток та абсолютна різниця → 1024 числа → 176 → одна оцінка.')
  }[r.kind]+t(' Softmax converts logits into probabilities across the given answers. A high probability does not guarantee a correct answer.',' Softmax перетворює оцінки (logits) на частки серед заданих варіантів. Висока частка не гарантує правильності.')
  if(r.temperature!==1)$('formula').textContent+=t(' For calibration, divide logits before softmax by ',' Для калібрування перед softmax ділимо логіти на ')+r.temperature.toFixed(2)+'.'
  $('final').replaceChildren(bars(r))
  choosePath()
}
function choosePath(){
  path=$('path').selectedIndex
  const r=rows[side]
  token=Math.max(0,r.paths[path].tokens.findIndex(t=>t.includes('not')))
  $('raw').textContent=r.texts[path]
  choices('mode',['Self-attention',...(r.cross?request.options.flatMap(s=>[s+' · Cross A',s+' · Cross B']):[])])
  draw()
}
function draw(){
  const p=rows[side].paths[path]
  buttons('tokens',p.tokens,token,i=>{token=i;draw()})
  ;[...$('tokens').children].forEach((el,i)=>el.append(node('b',p.ids[i])))
  const layers=['Embedding',...p.attention.map((_,i)=>i+1),'Final norm']
  buttons('layers',layers,layer,i=>{layer=i;draw()})
  const v=p.vectors[layer][token],max=Math.max(...v.map(Math.abs))||1
  $('vectorName').textContent=p.tokens[token]+' · '+layers[layer]+ ' · '+v.length+t(' dimensions',' координат')
  const c=$('wave'),ctx=c.getContext('2d')
  c.width=v.length*5
  ctx.clearRect(0,0,c.width,c.height)
  v.forEach((n,j)=>{
    ctx.fillStyle=n>=0?'#cdff32':'#a48aff'
    ctx.fillRect(j*5,90,4,-84*n/max)
  })
  $('coord').textContent=t('Scale ±','Шкала ±')+max.toFixed(3)+t(' · green + / violet − · hover over a bar',' · зелений + / фіолетовий − · наведіть на стовпчик')
  c.onpointermove=e=>{
    const j=Math.min(v.length-1,Math.max(0,Math.floor(e.offsetX/c.clientWidth*v.length)))
    $('coord').textContent=t('Dimension ','Координата ')+j+' = '+v[j]
  }
  attention()
}
function attention(){
  const r=rows[side],p=r.paths[path],cross=$('mode').selectedIndex-1,h=$('head').selectedIndex
  const l=Math.max(1,Math.min(p.attention.length,layer))
  const names=cross<0?p.tokens:[...r.paths[0].tokens,'∅']
  const values=cross<0?p.attention[l-1][h][token]:r.cross[h][cross]
  $('source').textContent=cross<0?t('Layer ','Шар ')+l+t(' · from token ',' · від токена ')+p.tokens[token]+t(' to every token in this block',' до всіх токенів блоку'):t('Reader · query over the text after final normalization. ∅ is a learned empty vector.','Reader · запит до тексту після Final norm. ∅ — навчений порожній вектор.')
  const max=Math.max(...values)||1
  $('weights').replaceChildren(...values.map((v,i)=>{
    const el=node('div',names[i])
    el.style.background='rgba(115,75,223,'+v/max+')'
    el.append(node('b',pct(v)))
    return el
  }))
}
async function removeWord(words,index){
  const id=++probe
  let pos=0
  const state=request.state.replace(/\S+/g,word=>pos++===index?'':word).replace(/ {2,}/g,' ').trim()
  buttons('words',words,index,i=>removeWord(words,i))
  $('edited').textContent=state||t('Enter at least two words.','Потрібно щонайменше два слова.')
  $('delta').replaceChildren()
  if(!state)return
  try{
    const changed=await Promise.all(request.models.map(model=>predict({...request,state,model,quick:true})))
    if(id!==probe)return
    changed.forEach((r,i)=>{
      const box=node('div',request.models[i],'mono')
      r.probs.forEach((p,j)=>{
        const diff=Number((100*(p-rows[i].probs[j])).toFixed(2))
        box.append(node('div',request.options[j]+' → '+pct(p)+' ('+(diff>0?'+':'')+diff.toFixed(2)+t(' pp)',' в.п.)')))
      })
      $('delta').append(box)
    })
  }catch(e){if(id===probe)$('edited').textContent=e.message}
}
async function init(){
  const models=await (await fetch('/models')).json()
  ;['Reader','Joint'].forEach((kind,i)=>{
    const card=node('article',''),line=node('div','','line'),select=node('select',''),output=node('div','')
    select.id='m'+i
    select.setAttribute('aria-label',t('Model ','Модель ')+(i?'B':'A'))
    output.id='out'+i
    line.append(node('small',i?'B':'A'),select)
    card.append(line,output)
    $('results').append(card)
    const remote = models.includes('v5.1 Kaggle GPU · Joint · 17') ? 'Kaggle GPU' : 'Kaggle CPU'
    const pilot = 'v5.1 '+(i?remote:'Mac')+' · Joint · 17'
    const compare = {'#mps51':'MPS','#modal51':'Modal'}[location.hash]
    const device = 'v5.1 '+(i?compare:'CPU')+' · Joint · 17'
    const initial = compare && models.includes(device) ? device : location.hash==='#pilot51' && models.includes(pilot) ? pilot : 'v5 · '+kind+' · 17'
    const versions = {
      '#v6':['v5.1','v6'], '#v61':['v6','v6.1'], '#v62':['v6.1','v6.2'],
      '#v63':['v6.3 17M','v6.3 68M'], '#v64':['v6.3 Nano','v6.4'], '#v65':['v6.4','v6.5'], '#v66':['v6.5','v6.6']
    }[location.hash]
    const joint = versions && versions[i]+' · Joint · 17'
    choices(select.id,models,models.indexOf(models.includes(joint) ? joint : initial))
    select.onchange=run
  })
  $('head').onchange=$('mode').onchange=attention
  $('path').onchange=choosePath
  $('example').onchange=()=>{preset();run()}
  document.querySelector('form').oninput=clear
  document.querySelector('form').onsubmit=e=>{e.preventDefault();run()}
  setupControls()
  if(location.hash==='#v6')$('example').selectedIndex=4
  if(['#v61','#v62','#v63'].includes(location.hash))$('example').selectedIndex=6
  if(location.hash==='#v66')$('example').selectedIndex=10
  if(location.hash==='#v65')$('example').selectedIndex=9
  if(location.hash==='#v64')$('example').selectedIndex=8
  preset()
  run()
}
const t=(en,uk)=>lang==='uk'?uk:en
let lang=localStorage.getItem('nano-lang')==='uk'?'uk':'en',answers=[]
init().catch(e=>$('status').textContent=e.message)

function warn(message){
  $('status').textContent=message
  $('options').focus()
  return false
}
function renderTags(){
  $('chips').replaceChildren(...answers.map((value,i)=>{
    const chip=node('span','','chip'),remove=node('button','×')
    remove.type='button'
    remove.setAttribute('aria-label',t('Remove ','Видалити ')+value)
    remove.onclick=()=>removeTag(i)
    chip.append(node('span',value),remove)
    return chip
  }))
  $('add').disabled=answers.length>=8
  $('options').placeholder=answers.length>=8?t('Limit reached','Досягнуто ліміту'):t('Add answer ↵','Додати варіант ↵')
}
function removeTag(i){
  answers.splice(i,1)
  clear()
  renderTags()
  $('options').focus()
}
function addTag(){
  const value=$('options').value.trim()
  if(!value)return true
  if(answers.includes(value))return warn(t('This answer already exists.','Цей варіант уже є.'))
  if(answers.length>=8)return warn(t('Maximum of 8 answers.','Максимум 8 варіантів.'))
  answers.push(value)
  $('options').value=''
  renderTags()
  clear()
  return true
}
function translate(){
  document.documentElement.lang=lang
  document.querySelectorAll('[data-uk]').forEach(el=>{
    el.dataset.en??=el.firstChild.nodeValue
    el.firstChild.nodeValue=t(el.dataset.en,el.dataset.uk)
  })
  document.querySelectorAll('[data-uk-label]').forEach(el=>{
    el.dataset.enLabel??=el.getAttribute('aria-label')
    el.setAttribute('aria-label',t(el.dataset.enLabel,el.dataset.ukLabel))
  })
  for(const button of $('language').children)button.setAttribute('aria-pressed',button.lang===lang)
  $('add').setAttribute('aria-label',t('Add answer','Додати варіант'))
  for(let i=0;i<2;i++)$('m'+i).setAttribute('aria-label',t('Model ','Модель ')+(i?'B':'A'))
  renderTags()
}
function setupControls(){
  translate()
  for(const button of $('language').children)button.onclick=()=>{
    if(lang===button.lang)return
    lang=button.lang
    localStorage.setItem('nano-lang',lang)
    translate()
    if(!$('detail').hidden){
      const current=[path,token,$('mode').selectedIndex]
      renderResults()
      $('path').selectedIndex=current[0]
      choosePath()
      token=current[1]
      $('mode').selectedIndex=current[2]
      draw()
    }else $('status').textContent=$('run').disabled?t('Computing predictions…','Обчислюємо прогнози…'):t('Run a comparison.','Запустіть порівняння.')
  }
  $('add').onclick=()=>{addTag();$('options').focus()}
  $('options').onkeydown=e=>{
    if(e.isComposing)return
    if(e.key==='Enter'){
      e.preventDefault()
      addTag()
    }else if(e.key==='Backspace'&&!e.target.value&&answers.length)removeTag(answers.length-1)
  }
}

function renderResults(){
  probe++
    rows.forEach((r,i)=>{
      const best=Math.max(...r.probs)
      $('out'+i).replaceChildren(node('div',request.options[r.probs.indexOf(best)]+' · '+pct(best),'winner'),bars(r),
        node('small',(r.temperature!==1?'T = '+r.temperature.toFixed(2)+' · ':'')+r.ms+t(' ms · predict() · ',' мс · predict() · ')+r.texts.length+t(' blocks',' блоків')))
    })
    $('status').textContent=rows[0].probs.indexOf(Math.max(...rows[0].probs))===rows[1].probs.indexOf(Math.max(...rows[1].probs))?t('Both models selected the same answer.','Моделі вибрали однакову відповідь.'):t('The models selected different answers.','Моделі вибрали різні відповіді.')
    $('detail').hidden=false
    $('edited').textContent=''
    $('delta').replaceChildren()
    const words=request.state.trim().split(/\s+/)
    buttons('words',words,-1,i=>removeWord(words,i))
    focusSide(side)
}
