// "Beat the model": guess which of two real past drives failed. Data: pairs.json.
import {$,el,num,date,load} from './drives.js';

const percent=(x,places=1)=>`${(x*100).toFixed(places)}%`;
// The order of each drive's counters in pairs.json: SMART 5, 187, 188, 197, 198.
const COUNTERS=['Reallocated sectors','Uncorrectable read errors','Command timeouts','Pending sectors','Offline uncorrectable'];
const NAMES=['Drive A','Drive B'];
let data, round, you, model;

function reading([value,change]){
  if(value===null)return 'not reported';
  const moved=change===null?'no earlier reading'
    :change?`${change>0?'up':'down'} ${num(Math.abs(change))}`:'no change';
  return `${num(value)}, ${moved}`;
}

const row=(name,text,cls='row')=>el('span',{class:cls},el('span',{},name),el('span',{},text));
const quiet=d=>d.counters.every(([value,change])=>value===0&&!change);
const score=played=>`You ${you} of ${played}. Model ${model} of ${played}.`;
const tally=(n,name)=>el('li',{},el('b',{},`${n} of ${data.pairs.length}`),el('span',{},name));

function show(){
  const {drives}=data.pairs[round];
  $('g-step').textContent=`Pair ${round+1} of ${data.pairs.length}. All five counters count problems the drive has noticed, so higher is worse. Changes are over the 30\u00a0days before that date.`
    +(drives.every(quiet)?' Both drives reported zero on all five counters, so there is little to go on.':' Counters that differ are in bold.');
  $('g-say').replaceChildren();
  $('g-next').hidden=true;
  $('g-pair').hidden=false;
  $('g-pair').replaceChildren(...drives.map((d,i)=>{
    const button=el('button',{type:'button',class:'pick'},el('b',{},NAMES[i]),
      row('Age',d.hours===null?'not reported':`${(d.hours/8766).toFixed(1)}\u00a0years powered on`),
      ...d.counters.map((c,j)=>row(COUNTERS[j],reading(c),reading(c)===reading(drives[1-i].counters[j])?'row':'row diff')));
    button.addEventListener('click',()=>choose(i));
    return button;
  }));
}

function choose(mine){
  const {drives,failed}=data.pairs[round], other=1-failed;
  const right=mine===failed, modelRight=drives[failed].chance>drives[other].chance;
  you+=right; model+=modelRight;
  [...$('g-pair').children].forEach((button,i)=>{
    button.disabled=true;
    if(i===mine)button.setAttribute('data-mine','');
    button.append(
      row('Outcome',`${i===failed?'Failed':'Did not fail'} within ${data.days}\u00a0days${i===mine?' (your pick)':''}`),
      row('Model’s chance of failing',percent(drives[i].chance,2)),
      row('Serial',drives[i].serial));
  });
  $('g-say').replaceChildren(
    el('p',{},el('b',{},`${NAMES[failed]} failed. You were ${right?'right':'wrong'}; the model was ${modelRight?'right':'wrong'}.`)),
    el('p',{},`It gave ${NAMES[failed]} a ${percent(drives[failed].chance,2)} chance and ${NAMES[other]} ${percent(drives[other].chance,2)}.`),
    el('p',{},score(round+1)));
  $('g-next').textContent=round+1<data.pairs.length?'Next pair':'See the result';
  $('g-next').hidden=false;
  $('g-next').focus();
}

function summary(){
  const r=data.right, n=data.pairs.length;
  $('g-step').textContent='Result';
  $('g-pair').hidden=true;
  $('g-say').replaceChildren(
    el('ul',{class:'counts'},tally(you,'you'),tally(model,'the model')),
    el('p',{},`Over every possible pair in this window, the model puts the failed drive first ${percent(r.model)} of the time. Counting how many of the five counters are above zero does so ${percent(r.warning_count)} of the time, and the 30\u2011day rise in SMART 187 alone ${percent(r.smart_187)} (many pairs tie there and count half).`),
    el('p',{},`Ordering a pair is much easier than finding failures: here one drive always fails, in the fleet only ${percent(data.failures/data.drives)} did (${num(data.failures)} of ${num(data.drives)}).`),
    el('p',{},'In the locked test’s top 100, the model had no clear lead over SMART 187 alone.'));
  $('g-next').textContent='Play again';
}

function start(){ round=0; you=0; model=0; show(); }

try{
  data=await load('pairs.json');
  $('g-intro').textContent=`Two real drives on ${date(data.cutoff)}. One failed within ${data.days}\u00a0days. Which one?`;
  $('g-next').addEventListener('click',()=>{
    if(round===data.pairs.length)start();
    else if(++round===data.pairs.length){summary();return}
    else show();
    $('g-pair').firstElementChild.focus();
  });
  start();
  $('pairs').hidden=false;
  if(['#beat','#pairs'].includes(location.hash))$('pairs').scrollIntoView();
}catch(error){
  console.error(error);  // the section stays hidden
}
