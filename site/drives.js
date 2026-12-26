export const $=id=>document.getElementById(id);
export const num=n=>n.toLocaleString('en-US');
const RULE='warning rule', SIGNAL='30-day change in SMART 187';
const NAMES={model:'Failcast model',[SIGNAL]:'30-day rise in SMART 187 alone',[RULE]:'Warning rule'};
const OUTCOME={f:'failed (hit)',s:'survived (miss)',l:'left without a failure (no hit)'};
const KINDS={'LOCKED TEST':'Locked test',BACKTEST:'Backtest',LIVE:'Live forecast'};
const DAY=864e5;
const utc=iso=>Date.parse(iso+'T00:00:00Z');
const MONTHS=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']; // en-GB says "Sept"
export const date=iso=>{const [y,m,d]=iso.split('-');return `${+d} ${MONTHS[m-1]} ${y}`};
export const days=n=>`${num(n)}\u00a0day${n===1?'':'s'}`;
let data, chances, span='182', all=false, pick=0, mark=0;

export function el(tag,attrs={},...kids){
  const node=document.createElement(tag);
  for(const [k,v] of Object.entries(attrs))k.startsWith('on')?node.addEventListener(k.slice(2),v):node.setAttribute(k,v);
  node.append(...kids);
  return node;
}

// Whole days from the visitor's own calendar date to the closing day.
function countdown(closes){
  const now=new Date(), left=Math.round((utc(closes)-Date.UTC(now.getFullYear(),now.getMonth(),now.getDate()))/DAY);
  if(left>0)return `${days(left)} until it closes`;
  return left===0?'closes today':'window closed, results not released yet';
}

// Chances are whole numbers of 1e-8, so "chance x failure cost > swap cost" needs no rounding.
const UNIT=1e8;
const above=(v,c,times=1)=>v*times*c.fail>c.swap*UNIT;
// A threshold can round to nothing, which must not read as a zero chance.
const line=t=>+(t*100).toFixed(2)?`a chance of ${+(t*100).toFixed(2)}%`:'a threshold below 0.01%';
export const about=n=>num(Math.round(n));

export function costs(){
  const read=(id,name)=>{
    const text=$(id).value.trim(), v=Number(text);
    const error=!text?`Enter the ${name} (a number above zero). The box is empty or not a number.`
      :v>0&&v<1e12?'':`The ${name} must be above zero and below a trillion.`;
    if($(id+'-e').textContent!==error)$(id+'-e').textContent=error;
    $(id).setAttribute('aria-invalid',!!error);
    return {v,error};
  };
  const fail=read('a-fail','cost of an unplanned failure'), swap=read('a-swap','cost of an early replacement');
  if(fail.error||swap.error)return {error:fail.error||swap.error};
  return {fail:fail.v,swap:swap.v,
    note:swap.v>=fail.v?'An early replacement costs at least as much as the failure it prevents, so no drive is worth replacing.':''};
}
const action=(p,c)=>{const v=Math.round(p*UNIT);return above(v,c)?'Replace':above(v,c,2)?'Watch':'Leave'};

function reason([signal,value]){
  const m=signal.match(/^(.*), change over (\d+) days$/);
  if(value===null)return `${signal}: not reported`;
  if(!m)return `${signal}: ${num(value)}`;
  return value?`${m[1]} ${value>0?'up':'down'} ${num(Math.abs(value))} in ${m[2]} days`:`${m[1]} unchanged over ${m[2]} days`;
}

// A signal and its own change read as one: "uncorrectable errors 191, up 168 in 30 days".
export function reasons(why){
  const base=s=>s.replace(/, change over \d+ days$/,''), said=new Set();
  return why.map(([signal])=>base(signal)).filter(name=>!said.has(name)&&said.add(name)).map(name=>{
    const own=why.filter(([s])=>base(s)===name).sort(([a],[b])=>a.length-b.length).map(reason);
    return own[0].startsWith(`${name}: `)
      ?[own[0].replace(': ',' '),...own.slice(1).map(text=>text.slice(name.length+1).trim())].join(', '):own.join(', ');
  }).join('; ');
}

// A share of 1, drawn.
function bar(share){
  const node=el('i',{'aria-hidden':'true'},el('i',{}));
  node.firstChild.style.width=share*100+'%';
  return node;
}

function publicView(){
  const live=data.live, w=live.windows[span], c=costs();
  const rest=` · ${span}-day window, ${date(w.opens)} to ${date(w.closes)} · ${w.status==='PENDING'?countdown(w.closes):'see the scoreboard'}`;
  // This view redraws as costs are typed; rewriting a live region would announce it every time.
  if($('p-state').textContent!==w.status+rest)$('p-state').replaceChildren(el('b',{},w.status),rest);
  const after=Math.round((utc(w.closes)-utc(live.published))/DAY), total=Math.round((utc(w.closes)-utc(w.opens))/DAY)+1;
  $('p-claim').textContent=`${live.statement} ${after<total/2
    ?`Most of this window had already happened by then: only ${days(after)} of ${num(total)} came after publishing. Only those were still in the future then.`
    :`Part of this window had already happened by then. ${days(after)} of ${num(total)} came after publishing. Only those were still in the future then.`}`;
  const cutoff=utc(live.data_cutoff);
  const mark=(utc(live.published)-cutoff)/(utc(w.closes)-cutoff)*100;
  $('p-ahead').style.width=100-mark+'%';
  // Moved back by the same share of its own width, the label touches the mark and never leaves the bar.
  $('p-when').textContent=`Published ${date(live.published)}`;
  $('p-when').style.cssText=`left:${mark}%;transform:translateX(-${mark}%)`;
  $('p-dates').replaceChildren(...[['Data ends',live.data_cutoff],['Window closes',w.closes]]
    .map(([name,day])=>el('span',{},name,el('br'),date(day))));
  $('p-expect').textContent=`The model expects about ${num(w.expected_failures)} failures among all ${num(live.drives)} drives, about ${num(w.expected_in_top_k)} of them among the ${w.top.length} listed. Expected totals have tended to run low.`;
  const shown=all?w.top:w.top.slice(0,10);
  $('p-rows').replaceChildren(...shown.map(([serial,p,why],i)=>el('tr',{},
    el('td',{},String(i+1)),
    el('th',{scope:'row'},el('code',{},serial),bar(p),el('span',{},reasons(why))),
    el('td',{},`${(p*100).toFixed(1)}%`),
    el('td',{},c.error?'Not set':action(p,c)))));
  $('p-more').textContent=all?'Show first 10':`Show all ${w.top.length}`;
  $('p-more').setAttribute('aria-expanded',all);
}

function actionView(){
  const c=costs();
  $('a-error').textContent=c.note??'';
  if(c.error){$('a-rule').textContent='No result until both costs are valid.';$('a-counts').replaceChildren();return}
  const count=times=>chances[span].filter(v=>above(v,c,times)).length;
  const swap=count(1), watch=count(2)-swap, r=c.swap/c.fail;
  $('a-rule').textContent=`Over ${span} days: `+(r<1?`replace above ${line(r)}, watch above ${line(r/2)}, otherwise leave.`
    :r<2?`replace none, watch above ${line(r/2)}, otherwise leave.`:'leave every drive.');
  $('a-counts').replaceChildren(...[['replace',swap],['watch',watch],['leave',data.live.drives-swap-watch]]
    .map(([name,n])=>el('li',{},el('b',{},num(n)),el('span',{},`${n===1?'drive':'drives'} to ${name}`))));
}

function proof(){
  const live=data.live;
  $('p-sums').replaceChildren(...Object.entries(live.sha256).map(([name,digest])=>
    el('div',{},el('dt',{},name),el('dd',{},el('code',{},digest)))));
  $('p-files').textContent=`SHA-256 of the ${Object.keys(live.sha256).length} files`;
  $('p-release').href=live.release; $('p-csv').href=live.csv;
}

const publishing=s=>s.kind==='BACKTEST'?'the simulated publishing date':'the publishing date';

function markText(s,i){
  const [serial,code,failed]=s.marks[i];
  const when=code==='f'?` on ${date(failed)}${s.published?`, ${failed>s.published?'after':failed<s.published?'before':'on'} ${publishing(s)}`:''}`
    :code==='s'?`: no failure by ${date(s.closes)}`:': stopped reporting with no recorded failure';
  return `Rank ${i+1}, ${serial}: ${OUTCOME[code]}${when}.`;
}

function score(){
  const s=data.scored[pick], model=s.lists.model;
  document.querySelectorAll('#s-picks button').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.pick===pick));
  $('s-title').textContent=`${KINDS[s.kind]}: top ${model.listed} from data to ${date(s.cutoff)}, ${s.days} days`;
  $('s-what').textContent=(s.kind==='LIVE'
    ?`Published on ${date(s.published)}, before the results were released.`
    :s.kind==='BACKTEST'
    ?`Made after the outcomes were known. The publishing date (${date(s.published)}) is simulated. Backtests overlap dates used to choose the settings, so they show that the loop works and are not new evidence.`
    :'Settings frozen first, then this test was opened once. It was scored as one window, with no publishing date.'
      +(s.days===182?' Part of this window had been seen before the test was opened.':''))
    +` The model expected about ${about(s.expected_failures)} failures among ${num(s.drives)} drives; ${num(s.failures)} happened.`;
  $('s-rows').replaceChildren(...['model',SIGNAL,RULE].map(key=>{
    const l=s.lists[key];
    return el('tr',key==='model'?{class:'own'}:{},el('th',{scope:'row'},NAMES[key]),
      el('td',{},el('span',{},String(l.hits)),bar(l.hits/l.listed)),el('td',{},String(l.misses)),el('td',{},String(l.left_without_a_failure)));
  }));
  const a=s.after, got=l=>`${l.hits} of ${l.listed}`;
  $('s-after').textContent=a?`After ${publishing(s)} only: hits out of the drives still on each list were ${got(a.model)} for the model, ${got(a[SIGNAL])} for SMART 187 alone and ${got(a[RULE])} for the warning rule.`:'';
  $('s-grid').replaceChildren(...s.marks.map(([,code],i)=>{
    const t=el('button',{type:'button',class:`tile o-${code}`,'aria-label':markText(s,i),onclick:()=>select(i)},String(i+1));
    if(code==='s')t.append(el('i',{class:'m miss'}));
    return t;
  }));
  const missed=s.marks.flatMap(([serial,code],i)=>code==='s'?[el('li',{},`Rank ${i+1}, `,el('code',{},serial))]:[]);
  $('s-missed-sum').textContent=`List the misses: ${missed.length} listed drives that survived`;
  $('s-missed').replaceChildren(...missed);
  select(0);
  onScore.forEach(f=>f(s));
}

// insights.js adds its parts to the picked window through these.
export const onScore=[];
export const picked=()=>data?.scored[pick];

function select(i,focus){
  mark=i;
  const tiles=$('s-grid').children;
  [...tiles].forEach((t,j)=>{t.setAttribute('aria-pressed',j===i);t.tabIndex=j===i?0:-1});
  $('s-say').textContent=markText(data.scored[pick],i);
  if(focus)tiles[i].focus();
}

function setSpan(value){
  span=value;
  document.querySelectorAll('[data-span]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.span===span));
  publicView(); actionView();
}

// How far short the expected totals fell in the locked test, one clause per window.
function low(){
  const [first,...rest]=data.scored.filter(s=>s.kind==='LOCKED TEST').sort((a,b)=>a.days-b.days);
  return `The chances have run low: in the locked test the model expected ${about(first.expected_failures)} failures where ${num(first.failures)} happened at ${first.days} days`
    +rest.map(s=>`, and ${about(s.expected_failures)} where ${num(s.failures)} happened at ${s.days} days`).join('')+'.';
}

export async function load(url){
  const reply=await fetch(url,{signal:AbortSignal.timeout(15000)});
  if(!reply.ok)throw new Error(reply.status);
  return reply.json();
}

try{
  let gaps;
  [data,gaps]=await Promise.all(['drives.json','chances.json'].map(load));
  // chances.json holds each window's sorted chances as steps from the one before.
  chances=Object.fromEntries(Object.entries(gaps).map(([days,list])=>{let v=0;return [days,list.map(step=>v+=step)]}));
  const live=data.live;
  $('a-low').textContent=low();
  $('a-start').textContent=`, ${['a-fail','a-swap'].map(id=>`$${num(+$(id).defaultValue)}`).join(' and ')}`;
  if(data.scored.some(s=>s.kind==='LIVE'))$('p-unscored').textContent='Part of it has been scored: see the scoreboard.';
  $('p-lead').textContent=`Published ${date(live.published)} from data up to ${date(live.data_cutoff)}. It ranks ${num(live.drives)} hard drives of one model (${live.drive_model}) by the chance that each fails, and lists the highest.`;
  for(const group of document.querySelectorAll('.spans'))
    group.append(...Object.keys(live.windows).sort((a,b)=>b-a).map(d=>
      el('button',{type:'button','data-span':d,onclick:()=>setSpan(d)},`${d} days`)));
  $('s-picks').append(...Object.entries(KINDS).flatMap(([kind,name])=>{
    const buttons=data.scored.flatMap((s,i)=>s.kind===kind?[el('button',{type:'button','data-pick':i,
      onclick:()=>{pick=i;score()}},`${date(s.cutoff)}, ${s.days} days`)]:[]);
    return buttons.length?[el('div',{class:'ctl',role:'group','aria-label':`${name}, data to`},
      el('span',{'aria-hidden':'true'},`${name}, data to`),...buttons)]:[];
  }));
  $('p-more').addEventListener('click',()=>{all=!all;publicView();if(!all)$('p-more').scrollIntoView({block:'center'})});
  for(const id of ['a-fail','a-swap'])$(id).addEventListener('input',()=>{publicView();actionView()});
  $('s-grid').addEventListener('keydown',k=>{
    const cols=getComputedStyle($('s-grid')).gridTemplateColumns.split(' ').length, n=data.scored[pick].marks.length;
    const to={ArrowRight:mark+1,ArrowLeft:mark-1,ArrowDown:mark+cols,ArrowUp:mark-cols,Home:0,End:n-1}[k.key];
    if(to===undefined)return;
    k.preventDefault();
    if(to>=0&&to<n)select(to,true);
  });
  proof(); setSpan(span); score();
  for(const node of document.querySelectorAll('.drv'))node.hidden=false;
  $('p-load').textContent='';
  // A link to #score arrives while that section is still hidden.
  document.getElementById(location.hash.slice(1))?.scrollIntoView();
}catch(error){
  console.error(error);
  $('p-load').textContent='The drive data did not load. Reload the page, or use the link below.';
  $('p-fallback').hidden=false;
}
