// The 100 test engines: tiles, alert rule and the detail panel.
const LINE=30, CAP=125, $=id=>document.getElementById(id);
const whole=Math.floor; // so 29.6 reads as 29, matching the below-30 rule
const flights=n=>`${n} flight${n===1?'':'s'}`;
let engines, rule='predicted', chosen;

const flagged=e=>e[rule]<LINE;
function outcome(e){
  const risk=e.true<LINE;
  return risk ? (flagged(e)?'caught':'miss') : (flagged(e)?'false':'healthy');
}
const WORDS={caught:'flagged correctly',miss:'missed',false:'false alarm',healthy:'not flagged, correctly'};

function sync(){
  const n={caught:0,miss:0,false:0,healthy:0};
  for(const e of engines){
    const o=outcome(e), t=e.tile; n[o]++;
    t.classList.toggle('on',flagged(e));
    t.setAttribute('aria-pressed',e===chosen);
    t.tabIndex=e===chosen?0:-1;
    t.setAttribute('aria-label',`Engine ${e.unit}: ${flights(whole(e[rule]))} ${rule==='predicted'?'predicted':'on the cautious estimate'}, ${WORDS[o]}`);
    t.textContent=whole(e[rule]);
    if(o==='miss'||o==='false'){const m=document.createElement('i');m.className='m '+o;t.append(m)}
  }
  document.querySelectorAll('[data-rule]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.rule===rule));
  $('sum').textContent=(rule==='predicted'
    ?'Flags an engine when the prediction is below 30 flights. '
    :'The numbers are now cautious estimates, and any below 30 is flagged. ')
    +`It catches ${n.caught} of the ${n.caught+n.miss} engines that were close to failure, misses ${n.miss} and raises ${n.false} false alarm${n.false===1?'':'s'}.`;
  detail();
}

function detail(){
  const e=chosen, at=v=>Math.min(v,CAP)/CAP*100+'%', o=outcome(e);
  $('name').textContent=`Engine ${e.unit}: ${WORDS[o]}`;
  const inside=e.low<=Math.min(e.true,CAP)&&Math.min(e.true,CAP)<=e.high;
  $('say').textContent=`Predicted ${flights(whole(e.predicted))} left, with an 80% range of ${whole(e.low)} to ${whole(e.high)}. It really had ${flights(e.true)} left, ${inside?'inside':'outside'} that range.`
    +(rule==='warning'?` Its cautious estimate is ${whole(e.warning)}.`:o==='miss'?` The prediction was just above the alert line.`:'');
  $('span').style.left=at(e.low); $('span').style.width=(e.high-e.low)/CAP*100+'%';
  $('pin').style.left=at(e.predicted); $('truth').style.left=at(e.true);
  $('detail').hidden=false;
}

function choose(e,focus){chosen=e;sync();if(focus)e.tile.focus()}

try{
  const reply=await fetch('engines.json',{signal:AbortSignal.timeout(15000)});
  if(!reply.ok)throw new Error(reply.status);
  engines=(await reply.json()).sort((a,b)=>a.predicted-b.predicted);
  for(const e of engines){
    const t=e.tile=document.createElement('button');
    t.type='button';t.className='tile';
    t.addEventListener('click',()=>choose(e));
    $('grid').append(t);
  }
  $('grid').addEventListener('keydown',k=>{
    const cols=getComputedStyle($('grid')).gridTemplateColumns.split(' ').length, i=engines.indexOf(chosen);
    const to={ArrowRight:i+1,ArrowLeft:i-1,ArrowDown:i+cols,ArrowUp:i-cols,Home:0,End:engines.length-1}[k.key];
    if(to===undefined)return;
    k.preventDefault();
    if(engines[to])choose(engines[to],true);
  });
  document.querySelectorAll('[data-rule]').forEach(b=>b.addEventListener('click',()=>{rule=b.dataset.rule;sync()}));
  choose(engines.find(e=>outcome(e)==='miss'));
}catch(error){
  console.error(error);
  $('sum').textContent='The engine data did not load. Reload the page, or see the results on GitHub.';
}
