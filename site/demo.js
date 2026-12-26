// Sabotage demo: break the readings in the browser, ask the live API once, replay its answer.
import {SIZES, SPREAD, DEFAULTS, DRIFT_CLEAN, body, engineFor, linkFor, movers, parseLink} from './sabotage.js';
const $ = id => document.getElementById(id);
// Plain name, then NASA’s code.
const NAMES = {
  s2: ['low-pressure compressor outlet temperature', 'T24'],
  s3: ['high-pressure compressor outlet temperature', 'T30'],
  s4: ['low-pressure turbine outlet temperature', 'T50'],
  s7: ['high-pressure compressor outlet pressure', 'P30'],
  s8: ['fan speed', 'Nf'],
  s9: ['core speed', 'Nc'],
  s11: ['high-pressure compressor static pressure', 'Ps30'],
  s12: ['fuel flow to pressure ratio', 'phi'],
  s13: ['corrected fan speed', 'NRf'],
  s14: ['corrected core speed', 'NRc'],
  s15: ['bypass ratio', 'BPR'],
  s17: ['bleed enthalpy', 'htBleed'],
  s20: ['high-pressure turbine coolant bleed', 'W31'],
  s21: ['low-pressure turbine coolant bleed', 'W32'],
};
const sensorName = s => `${NAMES[s][0]} (sensor ${s.slice(1)}, ${NAMES[s][1]})`;
// How each problem reads after a count of sensors.
const SEVERAL = {missing: 'have no reading now, or too many missing lately',
  frozen: 'have repeated one value for longer than sensors normally do',
  noisy: 'are jumping around more than normal',
  jump: 'have moved away from what the other sensors imply',
  drift: 'have been sitting away from what the other sensors imply'};
const cap = t => t[0].toUpperCase() + t.slice(1);
const flights = n => `${n} flight${n === 1 ? '' : 's'}`;
const spreads = n => `${n} spread${n === 1 ? '' : 's'}`;
const STATES = {TRUST:'Trust', CAUTION:'Caution', DONT_TRUST:'Do not trust'};
const way = z => `${z < 0 ? 'down' : 'up'} ${spreads(Math.abs(z))}`;
const KINDS = {
  freeze: {noun: 'freeze', what: 'The sensor repeats one reading from the start flight on.',
    chart: () => 'frozen'},
  noise: {noun: 'noise', what: 'Random noise is added to every reading from the start flight on.',
    size: n => spreads(n), chart: () => 'noisy'},
  shift: {noun: 'shift', what: 'Every reading from the start flight on is offset by the same amount.',
    size: way, chart: s => `shifted ${s.size < 0 ? 'down' : 'up'}`},
  unplug: {noun: 'unplugged sensor', what: 'The sensor sends nothing from the start flight on.',
    chart: () => 'unplugged'},
  swap: {what: 'The readings are replaced by those of an engine the model was never built for: one of NASA’s FD002 test engines. FD002 engines fly in six operating conditions, and the model learned from one.'},
  drift: {noun: 'drift', what: 'The readings creep further away each flight. The example this button loads fools Failcast: it never notices.',
    size: n => `${way(n)} per 100 flights`, chart: s => `drifting ${s.size < 0 ? 'down' : 'up'}`},
};
const real = r => r.problem !== 'short history';
// Plain words for one flight's reasons. More than three sensors are counted, not listed.
function explain(reasons) {
  if (!reasons.length) return 'No sensor looks wrong.';
  const flagged = reasons.filter(r => r.sensor), many = flagged.length > 3;
  const lines = reasons.filter(r => !many || !r.sensor).map(r => `${cap(r.sensor ? sensorName(r.sensor) : r.problem)}: `
    + `${r.detail.replace(/cycle/g, 'flight')}.`);
  if (!many) return lines.join(' ');
  const groups = Object.entries(Object.groupBy(flagged, r => r.problem)), [[only]] = groups;
  if (groups.length === 1) return [`${flagged.length} sensors at once ${SEVERAL[only]}.`, ...lines].join(' ');
  const counts = groups.map(([problem, list]) => `${list.length} ${list.length > 1 ? SEVERAL[problem] ?? problem : list[0].detail}`);
  return [`${flagged.length} sensors look wrong at once: ${counts.join(', ')}.`, ...lines].join(' ');
}
// The first flight where the detector pointed at this sabotage.
const noticed = (trace, s) => trace.find(step => s.sabotage === 'swap' ? step.reasons.some(real)
  : step.cycle >= s.from && step.reasons.some(r => r.sensor === s.sensor));
// Where the unbroken run of "do not trust" that lasts until now began.
const stoppedAt = steps => steps[steps.findLastIndex(s => s.state !== 'DONT_TRUST') + 1];
const still = matchMedia('(prefers-reduced-motion: reduce)');

let files, recordings, kind = 'freeze', run = null, frame = 0, request = null, touring = false;

const say = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };
const same = (a, b) => JSON.stringify(Object.entries(a).sort()) === JSON.stringify(Object.entries(b).sort());

function fields() {
  if (kind === 'swap') return {sabotage: kind};
  const s = {sabotage: kind, engine: +$('d-engine').value, sensor: $('d-sensor').value, from: +$('d-from').value};
  if (SIZES[kind]) s.size = +$('d-size').value;
  return s;
}

// The one place that sets what each control shows and whether it does anything.
function sync() {
  const swap = kind === 'swap', engine = $('d-engine'), size = $('d-size'), other = $('d-swap');
  document.querySelectorAll('[data-kind]').forEach(b => b.setAttribute('aria-pressed', b.dataset.kind === kind));
  other.hidden = !swap;
  if (swap) engine.value = 'swap';
  else if (engine.value === 'swap') engine.value = DEFAULTS.freeze.engine;
  engine.disabled = $('d-sensor').disabled = $('d-from').disabled = swap;
  size.disabled = !SIZES[kind];
  if (size.dataset.kind !== kind) {
    size.dataset.kind = kind;
    size.replaceChildren(...(SIZES[kind] ?? [null]).map(n => new Option(n === null ? 'Not used' : cap(KINDS[kind].size(n)), n ?? '')));
  }
  say('d-what', KINDS[kind].what);
  $('d-spread').hidden = !SIZES[kind];
  const last = engineFor(files, fields()).cycles.length - 1;
  $('d-from').max = last;
  say('d-hint', swap ? 'not used' : `2 to ${last}`);
  const f = fields();
  if (!swap) say('d-setup', `engine ${f.engine}, sensor ${f.sensor.slice(1)}, flight ${f.from}`);
  $('d-more').hidden = swap; // a swapped engine has no settings
  $('d-typical').hidden = kind !== 'freeze'; // it is about the freeze example
}

// Put a whole scenario into the controls.
function load(s) {
  kind = s.sabotage;
  if (kind !== 'swap') { $('d-engine').value = s.engine; $('d-sensor').value = s.sensor; $('d-from').value = s.from; }
  sync();
  if (s.size !== undefined) $('d-size').value = s.size;
}

function plainError(detail) {
  const list = Array.isArray(detail) ? detail.map(d => d.problem) : [detail];
  return list.join('; ').replace(/Value error, /g, '').replace(/cycle/g, 'flight');
}

async function ask(scenario, signal) {
  let response, json;
  const began = performance.now(), recording = recordings[scenario.sabotage];
  const recorded = same(scenario, recording.scenario);
  try {
    response = await fetch('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body(files, scenario)),
      signal: AbortSignal.any([signal, AbortSignal.timeout(recorded ? 2000 : 15000)])});
    if (response.status === 429 && !recorded) return {error: 'Too many requests just now. Wait a minute, then press Play.'};
    json = await response.json();
    if (response.status === 422) return {error: `The API did not accept this input: ${plainError(json.detail)}.`};
    if (response.ok && Number.isFinite(json.trace?.at(-1)?.unprotected)) return {reply: json, live: true, ms: Math.round(performance.now() - began)};
  } catch (error) {
    if (signal.aborted) throw error;
    console.warn(error);
  }
  if (recorded) return {reply: recording.reply, live: false};
  return {error: 'The live API did not give a prediction. Only the example each sabotage button loads has a recording: press one, or press Play to try again.'};
}

function guide(on) {
  touring = on;
  if (document.activeElement === $('d-stop')) document.querySelector('[data-kind]').focus({preventScroll: true}); // it is about to go
  $('d-stop').hidden = !on;
}

function clear() {
  cancelAnimationFrame(frame);
  run = null;
  $('d-chart').replaceChildren();
  for (const id of ['d-state', 'd-reason', 'd-flight', 'd-with', 'd-without', 'd-true', 'd-end', 'd-meta', 'd-record', 'd-copied']) say(id, '');
  delete $('d-state').dataset.state;
  $('d-out').hidden = false;
  $('d-why').hidden = true;
  $('d-out').classList.remove('stale');
}

// End whatever is running and return the signal of the run that replaces it.
function stop() {
  request?.abort();
  cancelAnimationFrame(frame);
  guide(false);
  $('d-out').classList.toggle('stale', !!run); // the last answer stays, greyed, until the next one
  $('d-play').classList.remove('due');
  $('d-status').classList.remove('failed');
  say('d-copied', '');
  say('d-status', '');
  say('d-caption', '');
  return (request = new AbortController()).signal;
}

// Put one answer on the page, ready to replay from flight 1.
function put(scenario, {reply, live, ms}) {
  clear();
  run = {...scenario, reply, e: engineFor(files, scenario), at: 0};
  say('d-record', live ? '' : 'Recording of an earlier reply: the live API was too slow or did not answer');
  say('d-meta', `Model ${reply.model}. ` + (live ? `Live reply in ${ms} ms, of which the model took ${Math.round(reply.latency_ms)} ms.` : 'Recorded reply, so no latency to show.'));
}

// Replay from the flight on screen to flight `to`. Never finishes if the run is dropped.
function replay(to, ms, signal) {
  return new Promise(done => {
    const start = run.at, began = performance.now();
    // Hurry to the fault, then slow down for the part worth watching.
    const fault = run.sabotage === 'swap' ? 0 : run.from - 1, lead = start < fault && fault < to ? .35 : 0, turn = lead ? fault : start;
    if (still.matches) { show(to); return done(); }
    const tick = now => {
      if (signal.aborted) return;
      const t = Math.max(0, Math.min(1, (now - began) / ms)); // the first frame can predate `began`
      const at = Math.max(1, Math.ceil(t < lead ? start + t / lead * (turn - start) : turn + (t - lead) / (1 - lead) * (to - turn)));
      show(at);
      if (at < to) frame = requestAnimationFrame(tick); else done();
    };
    frame = requestAnimationFrame(tick);
  });
}

// Resolves once enough of the chart is on screen to be worth playing.
function seen(signal) {
  return new Promise(done => {
    const watch = new IntersectionObserver(([chart]) => { if (chart.isIntersecting) { watch.disconnect(); done(); } }, {threshold: .4});
    watch.observe($('d-chart'));
    signal.addEventListener('abort', () => watch.disconnect());
  });
}

async function play(wait = false) {
  const scenario = fields(), signal = stop();
  say('d-status', 'Loading: asking the model…');
  let answer;
  try { answer = await ask(scenario, signal); } catch { return; } // replaced by a newer run
  if (signal.aborted) return;
  if (answer.error) {
    $('d-out').hidden = !run;
    $('d-status').classList.add('failed');
    return say('d-status', answer.error + (run ? ' Below is your last run, before this one.' : ''));
  }
  say('d-status', '');
  put(scenario, answer);
  if (wait && !still.matches) { show(1); await seen(signal); }
  replay(run.reply.trace.length, 4800, signal); // under 5 s, so it needs no pause button
}

// The guided run: about 20 seconds through the same code as Play. Both setups have recordings.
async function tour() {
  const {freeze, swap} = DEFAULTS, signal = stop();
  guide(true);
  const select = s => { load(s); history.replaceState(null, '', linkFor(fields())); };
  const step = async (caption, to, ms) => {
    say('d-caption', caption);
    await Promise.all([replay(to, Math.min(ms, 4000), signal), new Promise(r => setTimeout(r, ms))]);
    return !signal.aborted;
  };
  select(freeze);
  say('d-note', '');
  say('d-status', 'Loading: asking the model…');
  reveal('d-caption');
  let answers;
  try { answers = await Promise.all([freeze, swap].map(s => ask(s, signal))); } catch { return; }
  if (signal.aborted) return;
  say('d-status', '');
  put(freeze, answers[0]);
  const first = `1 of 4. Engine ${freeze.engine}, before the freeze. Both answers are the same, so the lines overlap.`;
  say('d-caption', first);
  reveal('d-caption'); // the caption pushes the chart down
  if (!await step(first, freeze.from - 1, 5000)) return;
  select(swap);
  put(swap, answers[1]);
  const other = run.reply.trace;
  if (!await step(`2 of 4. An unfamiliar engine. Failcast refuses to give a number; with no checks the model still says ${Math.round(other.at(-1).unprotected)}.`, other.length, 5000)) return;
  select(freeze);
  put(freeze, answers[0]);
  show(freeze.from - 1);
  const trace = run.reply.trace, n = trace.length, end = trace[n - 1];
  if (!await step(`3 of 4. Engine ${freeze.engine} again. Its ${NAMES[freeze.sensor][0]} sensor freezes at flight ${freeze.from}. Watch the two lines split.`, n - 1, 5000)) return;
  if (!await step(`4 of 4. The truth: ${run.e.true_left} flights were left. No checks said ${Math.round(end.unprotected)}, Failcast said ${Math.round(end.predicted)}. Your turn: break one.`, n, 5000)) return;
  guide(false);
}

// Any other control, or Escape, ends the guided run where a Play would have ended.
function cancel() {
  if (!touring) return;
  guide(false);
  request.abort();
  cancelAnimationFrame(frame);
  say('d-status', '');
  say('d-caption', '');
  if (run) show(run.reply.trace.length);
  if (!run || $('d-out').classList.contains('stale')) {
    if (run) say('d-status', 'Last run, before the guided run.');
    say('d-note', 'Stopped. Press Play to run these settings.');
  }
}

// On a small screen the answer is below the form: bring it into view, leaving focus where it is.
function reveal(id) {
  const box = $('d-chart').getBoundingClientRect();
  if (Math.min(box.bottom, innerHeight) - Math.max(box.top, 56) < box.height * .9) {
    $(id).scrollIntoView({behavior: still.matches ? 'auto' : 'smooth'});
  }
}

// Everything shown here comes from the reply, apart from the true flights left (NASA's answer file).
function show(at) {
  run.at = at;
  const {reply} = run, trace = reply.trace, step = trace[at - 1], n = trace.length;
  const stopped = step.state === 'DONT_TRUST';
  const named = [...new Set(step.reasons.filter(r => r.sensor).map(r => `sensor ${r.sensor.slice(1)}`))];
  const who = named.length > 3 ? `${named.length} sensors` : named.join(', ');
  const verdict = `Failcast says: ${STATES[step.state] ?? step.state}`, note = document.createElement('span');
  note.textContent = who && ` (${who})`;
  if (stopped || named.length > 1) note.className = 'long'; // hidden on phones, where it would wrap; the reason names them
  if ($('d-state').textContent !== verdict + note.textContent) $('d-state').replaceChildren(verdict, note); // announced only when it changes
  $('d-state').dataset.state = step.state;
  say('d-reason', explain(step.reasons));
  $('d-flight').textContent = `Flights left, as judged at flight ${step.cycle} of ${n}`;
  $('d-with').textContent = stopped ? 'No number' : step.predicted.toFixed(0);
  $('d-with').classList.toggle('none', stopped);
  $('d-without').textContent = step.unprotected.toFixed(0);
  $('d-miss').hidden = at < n || !fooled();
  $('d-true').textContent = at === n ? run.e.true_left : '?';
  draw(at);
  if (at === n) { say('d-end', ending()); why(); }
}

// Which readings moved the last prediction. The model starts every engine from the same number.
function why() {
  const {contributions, predicted, cycle, state} = run.reply;
  $('d-why').hidden = !contributions && state !== 'DONT_TRUST';
  if (!contributions) {
    $('d-moved').replaceChildren();
    say('d-why-note', '');
    return say('d-why-say', 'Failcast gave no number at the last flight, so there is no prediction to explain.');
  }
  const signed = v => `${v < 0 ? '\u2212' : '+'}${Math.abs(v).toFixed(1)}`, age = contributions.sensors.cycle;
  say('d-why-say', `The three sensors that moved Failcast’s last prediction most (${Math.round(predicted)} left, at flight ${cycle}):`);
  $('d-moved').replaceChildren(...movers(contributions).map(([sensor, value]) => {
    const item = document.createElement('li'), amount = document.createElement('b');
    amount.textContent = `${signed(value)}\u00a0flights`;
    item.append(cap(sensorName(sensor)), amount);
    return item;
  }));
  say('d-why-note', `These show how the model reached its number, not what is causing the wear. It starts every engine at ${Math.round(contributions.start)} flights.`
    + (age ? ` The engine’s age moved it ${signed(age)}; the other sensors make up the rest.` : ''));
}

// Wrong at the end, and no warning on the way.
const fooled = () => {
  const {trace} = run.reply, end = trace.at(-1);
  return !noticed(trace, run) && end.state === 'TRUST' && Math.abs(Math.round(end.predicted) - run.e.true_left) >= 10;
};

function ending() {
  const {reply, sabotage, sensor, from, e} = run, trace = reply.trace, n = trace.length, end = trace[n - 1];
  const truth = e.true_left, swap = sabotage === 'swap', caught = noticed(trace, run), noun = KINDS[sabotage].noun;
  const off = v => { const d = Math.round(v) - truth; return d ? `${flights(Math.abs(d))} too ${d > 0 ? 'high' : 'low'}` : 'the same as the truth'; };
  let text = `It really had ${flights(truth)} left after flight ${n}. No checks said ${Math.round(end.unprotected)}: ${off(end.unprotected)}. `;
  if (end.state === 'DONT_TRUST') {
    text += `Failcast gave no number: it said Do not trust from flight ${stoppedAt(trace).cycle}.`;
    const last = trace.findLast(s => s.predicted !== null);
    if (last && !swap) {
      const then = truth + n - last.cycle, d = Math.round(last.predicted) - then;
      text += ` Its last number, at flight ${last.cycle}, was ${Math.round(last.predicted)} when ${then} were left`
        + (d ? ` (${Math.abs(d)} too ${d > 0 ? 'high' : 'low'}).` : '.')
        + (then > 125 ? ' The model never counts above 125.' : '');
    }
    return text;
  }
  text += `Failcast said ${Math.round(end.predicted)}: ${off(end.predicted)}. `;
  if (caught) {
    const late = caught.cycle - (swap ? 1 : from);
    text += swap ? `It flagged the readings at flight ${caught.cycle} but still gave a number.`
      : `It noticed the ${NAMES[sensor][0]} sensor at flight ${caught.cycle}, ${late ? `${flights(late)} after the start` : 'the first flight of the sabotage'}.`
        + (end.reasons.some(r => r.sensor === sensor) ? ' While a sensor looks wrong, Failcast estimates it from the others.' : ' By the last flight it trusted that sensor again.');
  } else {
    text += `It never noticed ${swap ? 'that this is a different engine' : `the ${noun}`} and ended on ${STATES[end.state]}.`;
    if (fooled()) text += ' This one fools Failcast: the answer is wrong and nothing warned you.';
    if (Object.entries(DEFAULTS.drift).every(([key, value]) => run[key] === value)) text += ` The drift is not the whole error: untouched, the model already says ${DRIFT_CLEAN} here.`;
  }
  return text;
}
function node(tag, attrs, text) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== undefined) el.textContent = text;
  return el;
}

function draw(at) {
  const svg = $('d-chart'), {reply, sabotage, from, sensor, e} = run, trace = reply.trace, n = trace.length;
  const swap = sabotage === 'swap';
  const W = svg.clientWidth, H = svg.clientHeight, narrow = W < 420;
  const L = 30, R = narrow ? 34 : 96, T = narrow ? 62 : 46, B = 38;
  const top = Math.ceil(Math.max(e.true_left, ...trace.map(s => Math.max(s.unprotected, s.predicted ?? 0))) / 25) * 25;
  // Where the two answers first differ. Before that one line stands for both.
  const split = trace.findIndex(s => s.predicted === null || Math.abs(s.unprotected - s.predicted) >= .5);
  const x = c => L + (c - 1) / (n - 1) * (W - L - R), y = v => H - B - v / top * (H - T - B);
  const add = (...a) => svg.appendChild(node(...a));
  const path = (key, cls, first = 0) => {
    let d = '', pen = 'M';
    for (const s of trace.slice(first, at)) {
      if (s[key] === null) { pen = 'M'; continue; }
      d += `${pen}${x(s.cycle).toFixed(1)} ${y(s[key]).toFixed(1)}`;
      pen = 'L';
    }
    add('path', {d, class: cls});
  };
  svg.replaceChildren();
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  for (let v = 0; v <= top; v += 25) {
    add('line', {x1: L, x2: W - R, y1: y(v), y2: y(v), class: 'd-grid'});
    add('text', {x: L - 6, y: y(v) + 4, 'text-anchor': 'end'}, v);
  }
  for (const c of [1, Math.round(n / 2), n]) add('text', {x: x(c), y: H - 20, 'text-anchor': c === 1 ? 'start' : c === n ? 'end' : 'middle'}, c);
  add('text', {x: (L + W - R) / 2, y: H - 4, 'text-anchor': 'middle'}, 'Flight number');
  add('text', {x: 0, y: T - (narrow ? 48 : 13)}, 'Predicted flights left');
  const halt = stoppedAt(trace.slice(0, at)), caught = noticed(trace.slice(0, at), run);
  const label = (up, text) => add('text', {x: W, y: T - up, 'text-anchor': 'end', class: 'd-ink'}, text);
  if (halt) {
    add('rect', {x: x(halt.cycle), y: y(top), width: Math.max(0, x(n) - x(halt.cycle)), height: y(0) - y(top), class: 'd-gap'});
    label(16, `Failcast stopped at flight ${halt.cycle}: no number`);
  } else if (caught) {
    label(16, `Failcast noticed at flight ${caught.cycle}`);
  } else if (at === n) {
    label(16, 'Failcast never noticed');
  }
  if (swap) label(32, 'A different kind of engine from flight 1');
  else if (at >= from) {
    add('line', {x1: x(from), x2: x(from), y1: y(top), y2: y(0), class: 'd-cut'});
    label(32, `Sensor ${sensor.slice(1)} ${KINDS[sabotage].chart(run)} from flight ${from}${narrow ? '' : ' (dotted line)'}`);
  }
  // The gap the checks close, or leave.
  let gap = '';
  for (let i = Math.max(1, split); split >= 0 && i < at; i++) {
    const a = trace[i - 1], b = trace[i];
    if (a.predicted === null || b.predicted === null) continue;
    gap += `M${x(a.cycle)} ${y(a.unprotected)}L${x(b.cycle)} ${y(b.unprotected)}L${x(b.cycle)} ${y(b.predicted)}L${x(a.cycle)} ${y(a.predicted)}Z`;
  }
  add('path', {d: gap, class: 'd-split'});
  path('predicted', 'd-safe');
  if (split >= 0) path('unprotected', 'd-raw', Math.max(0, split - 1));
  if (at === n) add('circle', {cx: x(n) - 1, cy: y(e.true_left), r: 6, class: 'd-truth'});
  // Each line's own number at its tip, pushed apart when they are close.
  const tip = trace[at - 1], tags = [];
  if (split >= 0 && at > split) tags.push(['No checks', tip.unprotected], ['Failcast', tip.predicted]);
  else if (at === n) tags.push(['Both', tip.unprotected]);
  if (at === n) tags.push(['Truth', e.true_left]);
  const shown = tags.filter(([, v]) => v !== null).sort((a, b) => b[1] - a[1]), ys = [];
  shown.forEach(([, v], i) => ys.push(Math.max(y(v) + 4, i ? ys[i - 1] + 15 : 0)));
  for (let i = ys.length - 1, floor = y(0) + 4; i >= 0; i--, floor -= 15) ys[i] = Math.min(ys[i], floor);
  shown.forEach(([name, v], i) => add('text', {x: x(tip.cycle) + 10, y: ys[i], class: 'd-ink'}, narrow ? Math.round(v) : `${name} ${Math.round(v)}`));
}

// The header link for the last section whose heading has come into the upper part of the screen.
function here() {
  const links = [...document.querySelectorAll('.top nav a')];
  const now = links.findLast(a => { const h = $(a.hash.slice(1)); return h.offsetParent && h.getBoundingClientRect().top < innerHeight * .4; });
  for (const a of links) if (a === now) a.setAttribute('aria-current', 'location'); else a.removeAttribute('aria-current');
}
addEventListener('scroll', here, {passive: true});

function fromLink() {
  const {chosen, bad} = parseLink(files, location.search);
  if (bad.length) say('d-note', `The link had an invalid or unused ${bad.join(', ')}, so the default is used there.`);
  return chosen;
}

try {
  [files, recordings] = await Promise.all(['demo/engines.json', 'demo/recordings.json'].map(async url => {
    const r = await fetch(url, {signal: AbortSignal.timeout(15000)});
    if (!r.ok) throw new Error(`${url}: ${r.status}`);
    return r.json();
  }));
  for (const e of files) {
    if (!e.set) $('d-engine').add(new Option(`Engine ${e.unit} (${flights(e.cycles.length)} recorded)`, e.unit));
    else {
      const other = new Option(`${e.set} test engine ${e.unit}`, 'swap');
      other.id = 'd-swap';
      $('d-engine').add(other);
    }
  }
  for (const s of Object.keys(SPREAD)) $('d-sensor').add(new Option(`Sensor ${s.slice(1)}: ${NAMES[s][0]} (${NAMES[s][1]})`, s));
  load(fromLink());
  $('d-form').addEventListener('invalid', () => { $('d-more').open = true; }, true); // or its message has nowhere to show
  $('d-form').addEventListener('change', () => {
    stop();
    $('d-play').classList.add('due');
    if (run) say('d-status', 'Last run, before your change.');
    say('d-note', '');
    sync();
    const max = +$('d-from').max;
    if (kind !== 'swap' && +$('d-from').value > max) {
      $('d-from').value = max;
      sync();
      say('d-note', `This engine’s start flight can be ${max} at most, so it moved there.`);
    }
    say('d-note', $('d-note').textContent || 'Press Play to run these settings.');
  });
  const runNow = (note = '') => { say('d-note', note); history.replaceState(null, '', linkFor(fields())); play(); };
  // Play right after typing keeps the word that the start flight was moved.
  $('d-form').addEventListener('submit', event => {
    event.preventDefault();
    const note = $('d-note').textContent;
    runNow(note.endsWith('moved there.') ? note : '');
    reveal('d-caption');
  });
  document.querySelectorAll('[data-kind]').forEach(b => b.addEventListener('click', () => {
    load(DEFAULTS[b.dataset.kind]);
    runNow();
    reveal('demo');
  }));
  $('d-copy').addEventListener('click', async () => {
    if (!$('d-form').reportValidity()) return;
    history.replaceState(null, '', linkFor(fields()));
    try {
      await navigator.clipboard.writeText(location.href);
      say('d-copied', 'Link copied.');
    } catch {
      say('d-copied', 'Copying did not work. The address bar has the link.');
    }
  });
  $('d-go').addEventListener('click', tour);
  for (const type of ['pointerdown', 'click', 'input']) $('demo-box').addEventListener(type, event => {
    if (event.target.closest('button, select, input')) cancel();
  }, true);
  document.addEventListener('keydown', event => { if (event.key === 'Escape') cancel(); });
  $('d-fields').disabled = false;
  for (const b of document.querySelectorAll('#demo-box button, #d-go')) b.disabled = false;
  new ResizeObserver(() => run && draw(run.at)).observe($('d-chart'));
  play(true);
} catch (error) {
  console.error(error);
  $('d-out').hidden = true;
  $('d-status').classList.add('failed');
  say('d-status', 'The demo data did not load. Reload the page.');
}
