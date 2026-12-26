// The parts drawn from insights.json. If it does not load, they stay hidden.
import {$,el,num,date,days,costs,reasons,load,picked,onScore} from './drives.js';

let data, win, rise=0;

const put=(id,text)=>{if($(id).textContent!==text)$(id).textContent=text};
const money=n=>`$${n.toLocaleString('en-US',{minimumFractionDigits:n%1?2:0,maximumFractionDigits:2})}`;

function press(id,index){
  [...$(id).querySelectorAll('button')].forEach((b,i)=>b.setAttribute('aria-pressed',i===index));
}

// Why there is no savings figure: in the shortest windows the hits mostly failed before publishing.
function tooLate(){
  const short=Math.min(...data.windows.map(w=>w.days));
  const [before,hits]=data.windows.filter(w=>w.days===short)
    .reduce(([b,h],w)=>[b+w.warning.before,h+w.warning.days.length],[0,0]);
  return `in the ${short}-day backtests, ${num(before)} of the model’s ${num(hits)} hits had already failed by the simulated publishing day, so a replacement could not have saved them.`;
}

function rule(){
  const w=data.windows[win], [atLeast,listed,mine,model]=w.rises[rise], c=costs();
  press('r-windows',win); press('r-rises',rise);
  put('r-lists',`Your rule lists every drive whose SMART 187 (read errors it could not fix) rose by at least ${num(atLeast)} in ${days(data.rise_days)}. That is ${num(listed)} drives here, so the model also lists its top ${num(listed)}.`);
  put('r-what',`${num(w.no_reading)} ${w.no_reading===1?'drive':'drives'} had no reading ${days(data.rise_days)} earlier, so the rule could not list ${w.no_reading===1?'it':'them'}.`);
  const more=mine[0]-model[0];
  put('r-say',more===0?`A tie: each list caught ${num(mine[0])} of the failures.`
    :`${more>0?'Your rule':'The model'} caught ${num(Math.abs(more))} more: your rule ${num(mine[0])}, the model ${num(model[0])}.`);
  const row=(name,a,b,attrs={})=>el('tr',attrs,el('th',{scope:'row'},name),el('td',{},a),el('td',{},b));
  const counts=['Failed (hit)','Survived (a wasted replacement)','Left with no failure']
    .map((name,i)=>row(name,num(mine[i]),num(model[i])));
  const spend=c.error?[]:[row('Cost of replacing survivors',money(mine[1]*c.swap),money(model[1]*c.swap),{class:'total'})];
  $('r-rows').replaceChildren(row('Drives listed',num(listed),num(listed)),...counts,...spend);
  const link=el('a',{href:'#action'},'Replace, watch or leave');
  $('r-cost').replaceChildren(...c.error?[`No cost shown. ${c.error} Fix it under `,link,'.']
    :[`Uses your cost of ${money(c.swap)} a replacement, set under `,link,'.']);
  put('r-savings',`Drives that left are unknown, not survivors. No savings figure: ${tooLate()}`);
}

const svg=(tag,attrs)=>{
  const node=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
  return node;
};

// One dot per hit. Days close together share a column, so dots stack instead of hiding each other.
// Columns are counted from the publishing day, so none holds days from both sides of its line.
function strip(w){
  const bin=Math.ceil(w.end/45), stacks={};
  const at=w.days.map(day=>{const column=Math.ceil((day-w.publishing_day)/bin);stacks[column]=(stacks[column]??0)+1;return [column,stacks[column]]});
  const height=Math.max(...Object.values(stacks))*8+8, x=day=>`${day/w.end*100}%`;
  $('w-svg').setAttribute('height',height);
  $('w-svg').replaceChildren(svg('line',{x1:0,x2:'100%',y1:height-1,y2:height-1}),
    ...at.map(([column,n])=>svg('circle',{cx:x(Math.max(0,Math.min(w.publishing_day+(column-.5)*bin,w.end))),cy:height-n*8,r:3})),
    svg('line',{class:'cut-line',x1:x(w.publishing_day),x2:x(w.publishing_day),y1:0,y2:height}));
  $('w-from').textContent='Data cutoff';
  $('w-to').textContent=`Day ${num(w.end)}, window closes`;
}

function warning(s,w){
  const locked=s.kind==='LOCKED TEST';
  $('w-box').hidden=!w||s.kind==='LIVE';
  if($('w-box').hidden)return;
  const {before,publishing_day}=w.warning, hits=w.warning.days.length, after=hits-before;
  $('w-strip').hidden=locked;
  if(locked){
    $('w-say').textContent=`The locked test had no publishing date. The backtest with the same data cutoff and length did: only ${num(after)} of its ${num(hits)} model hits came after its simulated publishing day, ${date(w.published)}.`;
    return;
  }
  $('w-say').textContent=`${before>hits/2?'Most hits came before publishing. ':''}Of the model’s ${num(hits)} hits, ${num(before)} had already failed by the simulated publishing day (${date(w.published)}, day ${num(publishing_day)} after the data cutoff) and ${num(after)} failed after it. The median hit failed ${num(w.warning.median)} days after the data cutoff. Exploratory: made after these outcomes were known.`;
  strip(w.warning);
}

const counters=()=>`${data.counters.slice(0,-1).join(', ')} and ${data.counters.at(-1)}`;
const item=(serial,rank,rest)=>el('li',{},`Rank ${num(rank)}, `,el('code',{},serial),rest);
const percent=share=>`${Math.round(share*100)}%`;

function misses(s,w){
  const show=s.kind==='BACKTEST'&&!!w;
  // For a backtest the report lists the survivors with their signals, so the bare list goes.
  $('m-box').hidden=!show; $('s-bare').hidden=show;
  if(!show)return;
  const m=w.misses, listed=s.lists.model.listed, {seen,none,unknown}=m.warning_sign;
  const {later}=m.sign_before_failing;
  const share=m.share_with_no_warning_sign, all=m.share_of_all_drives_with_no_warning_sign;
  $('m-sum').textContent=`Miss report: ${num(m.failures)} failures the top ${num(listed)} never held, ${num(m.survived.length)} listed drives that survived`;
  $('m-never').textContent=`The top ${num(listed)} never held ${num(m.failures)} of the drives that failed. The model’s median rank for them was ${num(m.median_rank)}.`;
  $('m-ranks').replaceChildren(...m.ranks.map(([from,to,n])=>el('tr',{},el('th',{scope:'row'},`${num(from)} to ${num(to)}`),el('td',{},num(n)))));
  $('m-sign').textContent=`${num(none)} of these ${num(m.failures)} failures (${percent(share)}) showed no warning sign on the cutoff day: SMART ${counters()} all read zero and none had changed in ${days(data.rise_days)}. Among all active drives the share with no sign was ${percent(all)}. ${num(later)} of those ${num(none)} showed one later, before the day they failed. `
    +`${num(seen)} of the ${num(m.failures)} showed a sign on the cutoff day${unknown?` and ${num(unknown)} had a value missing`:''}.`;
  $('m-low').replaceChildren(...m.lowest.map(([rank,serial,p])=>item(serial,rank,`, chance ${(p*100).toFixed(2)}%`)));
  $('m-survived').replaceChildren(...m.survived.map(([rank,serial,why])=>item(serial,rank,`: ${reasons(why)}`)));
}

// The backtest behind the picked window, or the one with the same cutoff and length.
function scored(s){
  const w=data.windows.find(w=>w.cutoff===s.cutoff&&w.days===s.days);
  warning(s,w);
  misses(s,w);
}

function setUp(){
  data.windows.sort((a,b)=>b.cutoff.localeCompare(a.cutoff)||a.days-b.days); // as the scoreboard
  const windows=data.windows.length, rises=data.windows[0].rises, {wins,ties,losses}=data.tally;
  $('r-windows').append(...data.windows.map((w,i)=>el('button',{type:'button',onclick:()=>{win=i;rule()}},`${date(w.cutoff)}, ${days(w.days)}`)));
  $('r-rises').append(...rises.map(([n],i)=>el('button',{type:'button',onclick:()=>{rise=i;rule()}},num(n))));
  // The newest of the shortest windows.
  const short=Math.min(...data.windows.map(w=>w.days));
  win=data.windows.reduce((best,w,i)=>w.days===short&&(best<0||w.cutoff>data.windows[best].cutoff)?i:best,-1);
  $('r-tally').textContent=`Exploratory: made after these outcomes were known. Across all ${num(wins+ties+losses)} comparisons (${num(windows)} windows, ${num(rises.length)} values), the simple rule caught more than the model in ${num(wins)}, tied in ${num(ties)} and caught fewer in ${num(losses)}. The locked test found no clear lead for the model over ranking by this same rise. The lists are nested, and the windows overlap each other and the dates used to choose or test the settings. Most gaps are small enough to be chance, so these are not separate results.`;
  for(const id of ['a-fail','a-swap'])$(id).addEventListener('input',rule);
  put('s-counters',` (${counters()})`);
  rule();
  $('r-section').hidden=false;
  onScore.push(scored); scored(picked());
}

// drives.js has already said so if its own data did not load.
if(picked())try{
  data=await load('insights.json');
  setUp();
  document.getElementById(location.hash.slice(1))?.scrollIntoView();
}catch(error){
  console.error(error);
}
