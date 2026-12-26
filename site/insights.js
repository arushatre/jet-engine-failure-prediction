// The parts drawn from insights.json. If it does not load, they stay hidden.
import {$,el,num,date,days,about,costs,load,picked} from './drives.js';

let data, win, rise=0;

const put=(id,text)=>{if($(id).textContent!==text)$(id).textContent=text};
const money=n=>`$${about(n)}`;

function press(id,index){
  [...$(id).querySelectorAll('button')].forEach((b,i)=>b.setAttribute('aria-pressed',i===index));
}

function rule(){
  const w=data.windows[win], [atLeast,listed,mine,model]=w.rises[rise], c=costs();
  press('r-windows',win); press('r-rises',rise);
  put('r-what',`Your rule lists every drive whose SMART 187 (read errors it could not fix) rose by at least ${num(atLeast)} in ${days(data.rise_days)}. That is ${num(listed)} drives here, so the model also lists its top ${num(listed)}. ${num(w.no_reading)} ${w.no_reading===1?'drive':'drives'} had no reading ${days(data.rise_days)} earlier, so the rule could not list ${w.no_reading===1?'it':'them'}.`);
  const more=mine[0]-model[0];
  put('r-say',more===0?`A tie: each list caught ${num(mine[0])} of the failures.`
    :`${more>0?'Your rule':'The model'} caught ${num(Math.abs(more))} more: your rule ${num(mine[0])}, the model ${num(model[0])}.`);
  const row=(name,a,b)=>el('tr',{},el('th',{scope:'row'},name),el('td',{},a),el('td',{},b));
  const counts=['Failed (hit)','Survived (a wasted swap)','Left with no failure']
    .map((name,i)=>row(name,num(mine[i]),num(model[i])));
  const spend=c.error?[]:[
    row('Swap cost',money(listed*c.swap),money(listed*c.swap)),
    row('Failure cost avoided',money(mine[0]*c.fail),money(model[0]*c.fail)),
    row('Avoided minus swaps',...[mine,model].map(l=>{const net=l[0]*c.fail-listed*c.swap;return `${net<0?'-':''}${money(Math.abs(net))}`}))];
  $('r-rows').replaceChildren(row('Drives listed',num(listed),num(listed)),...counts,...spend);
  put('r-cost',c.error?`No costs shown. ${c.error} Fix it under “Replace, watch or leave”.`
    :`Costs use your figures under “Replace, watch or leave”: ${money(c.fail)} a failure, ${money(c.swap)} a swap. They assume every listed drive is swapped and that each hit then avoids the whole failure cost.`);
}

function setUp(){
  const windows=data.windows.length, rises=data.windows[0].rises, {wins,ties,losses}=data.tally;
  $('r-windows').append(...data.windows.map((w,i)=>el('button',{type:'button',onclick:()=>{win=i;rule()}},`${date(w.cutoff)}, ${days(w.days)}`)));
  $('r-rises').append(...rises.map(([n],i)=>el('button',{type:'button',onclick:()=>{rise=i;rule()}},num(n))));
  // The newest of the shortest windows.
  const short=Math.min(...data.windows.map(w=>w.days));
  win=data.windows.reduce((best,w,i)=>w.days===short&&(best<0||w.cutoff>data.windows[best].cutoff)?i:best,-1);
  $('r-tally').textContent=`Exploratory: made after these outcomes were known. The windows overlap, so they are not ${num(windows)} separate results. Across all ${num(wins+ties+losses)} comparisons (${num(windows)} windows, ${num(rises.length)} values), the simple rule caught more than the model in ${num(wins)}, tied in ${num(ties)} and caught fewer in ${num(losses)}. The locked test found no clear lead for the model over ranking by this same rise.`;
  for(const id of ['a-fail','a-swap'])$(id).addEventListener('input',rule);
  rule();
  $('r-section').hidden=false;
}

// drives.js has already said so if its own data did not load.
if(picked())try{
  data=await load('insights.json');
  setUp();
  document.getElementById(location.hash.slice(1))?.scrollIntoView();
}catch(error){
  console.error(error);
}
