// Sabotage demo: break the readings in the browser, ask the live API once, replay its answer.
import {SIZES, SPREAD, DEFAULTS, body, engineFor} from './sabotage.js';
const $ = id => document.getElementById(id);
const NAMES = {
  s2: 'low-pressure compressor outlet temperature (T24)',
  s3: 'high-pressure compressor outlet temperature (T30)',
  s4: 'low-pressure turbine outlet temperature (T50)',
  s7: 'high-pressure compressor outlet pressure (P30)',
  s8: 'fan speed (Nf)',
  s9: 'core speed (Nc)',
  s11: 'high-pressure compressor static pressure (Ps30)',
  s12: 'fuel flow to pressure ratio (phi)',
  s13: 'corrected fan speed (NRf)',
  s14: 'corrected core speed (NRc)',
  s15: 'bypass ratio (BPR)',
  s17: 'bleed enthalpy (htBleed)',
  s20: 'high-pressure turbine coolant bleed (W31)',
  s21: 'low-pressure turbine coolant bleed (W32)',
};
const sensorName = s => `sensor ${s.slice(1)}, ${NAMES[s] ?? s}`;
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
  drift: {noun: 'drift', what: 'The readings creep further away each flight. The example this button loads beats the detector: Failcast never notices it. Part of that answer’s error is the model’s own, since it reads this engine low even untouched.',
    size: n => `${way(n)} per 100 flights`, chart: s => `drifting ${s.size < 0 ? 'down' : 'up'}`},
};
const real = r => r.problem !== 'short history';
// Plain words for one flight's reasons. More than three sensors are counted, not listed.
function explain(reasons) {
  const flagged = reasons.filter(r => r.sensor), many = flagged.length > 3;
  const lines = reasons.filter(r => !many || !r.sensor).map(r => `${cap(r.sensor ? sensorName(r.sensor) : r.problem)}: `
    + `${r.sensor ? `${r.problem}, ` : ''}${r.detail.replace(/cycle/g, 'flight')}.`);
  if (!many) return lines.join(' ');
  const counts = Object.entries(Object.groupBy(flagged, r => r.problem))
    .map(([problem, list]) => `${list.length} ${problem} (${list[0].detail})`);
  return [`${flagged.length} sensors look wrong at once: ${counts.join(', ')}.`, ...lines].join(' ');
}
// The first flight where the detector pointed at this sabotage.
const noticed = (trace, s) => trace.find(step => s.sabotage === 'swap' ? step.reasons.some(real)
  : step.cycle >= s.from && step.reasons.some(r => r.sensor === s.sensor));
// Where the unbroken run of "do not trust" that lasts until now began.
const stoppedAt = steps => steps[steps.findLastIndex(s => s.state !== 'DONT_TRUST') + 1];
const still = matchMedia('(prefers-reduced-motion: reduce)');

let files, recordings, kind = 'freeze', run = null, frame = 0, request = null;

const say = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };
const same = (a, b) => JSON.stringify(Object.entries(a).sort()) === JSON.stringify(Object.entries(b).sort());

function fields() {
  if (kind === 'swap') return {sabotage: kind};
  const s = {sabotage: kind, engine: +$('d-engine').value, sensor: $('d-sensor').value, from: +$('d-from').value};
  if (SIZES[kind]) s.size = +$('d-size').value;
  return s;
}

const link = () => `?${new URLSearchParams(fields())}`;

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
    size.replaceChildren(...(SIZES[kind] ?? [null]).map(n => new Option(n === null ? 'Not used' : KINDS[kind].size(n), n ?? '')));
  }
  say('d-what', KINDS[kind].what + (SIZES[kind] ? ' One spread is how much that sensor normally wobbles from flight to flight on a healthy engine.' : ''));
  const last = engineFor(files, fields()).cycles.length - 1;
  $('d-from').max = last;
  say('d-hint', swap ? 'not used' : `2 to ${last}`);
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
  const began = performance.now();
  try {
    response = await fetch('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body(files, scenario)),
      signal: AbortSignal.any([signal, AbortSignal.timeout(4000)])});
    json = await response.json();
    if (response.status === 422) return {error: `The API did not accept this input: ${plainError(json.detail)}.`};
    if (response.ok && json.trace?.length) return {reply: json, live: true, ms: Math.round(performance.now() - began)};
  } catch (error) {
    if (signal.aborted) throw error;
    console.warn(error);
  }
  const recording = recordings[scenario.sabotage];
  if (same(scenario, recording.scenario)) return {reply: recording.reply, live: false};
  return {error: 'The live API did not give a prediction. Only the example each Sabotage button loads has a recording: press one of those buttons, or press Play to try again.'};
}

function clear() {
  cancelAnimationFrame(frame);
  run = null;
  $('d-chart').replaceChildren();
  for (const id of ['d-state', 'd-reason', 'd-now', 'd-end', 'd-meta', 'd-record', 'd-copied']) say(id, '');
  delete $('d-state').dataset.state;
}

function stop() {
  request?.abort();
  clear();
  say('d-status', '');
}

async function play() {
  const scenario = fields();
  stop();
  const {signal} = request = new AbortController();
  say('d-status', 'Loading: asking the model…');
  let answer;
  try { answer = await ask(scenario, signal); } catch { return; } // replaced by a newer run
  if (answer.error) return say('d-status', answer.error);
  say('d-status', '');
  const {reply, live, ms} = answer;
  run = {...scenario, reply, e: engineFor(files, scenario), at: 1};
  say('d-record', live ? '' : 'Recording: the live API did not give a prediction');
  say('d-meta', `Model ${reply.model}. ` + (live ? `Live reply in ${ms} ms, of which the model took ${Math.round(reply.latency_ms)} ms.` : 'Recorded reply, so no latency to show.'));
  const n = reply.trace.length;
  if (still.matches) return show(n);
  const began = performance.now();
  const tick = now => {
    const at = Math.max(1, Math.min(n, Math.ceil((now - began) / 8000 * n)));
    show(at);
    if (at < n) frame = requestAnimationFrame(tick);
  };
  frame = requestAnimationFrame(tick);
}

// Everything shown here comes from the reply, apart from the true flights left (NASA's answer file).
function show(at) {
  run.at = at;
  const {reply} = run, trace = reply.trace, step = trace[at - 1], n = trace.length;
  const stopped = step.state === 'DONT_TRUST';
  const named = [...new Set(step.reasons.filter(r => r.sensor).map(r => `sensor ${r.sensor.slice(1)}`))];
  const who = named.length > 3 ? `${named.length} sensors` : named.join(', ');
  say('d-state', `State: ${STATES[step.state] ?? step.state}${who && ` (${who})`}`); // announced only when it changes
  $('d-state').dataset.state = step.state;
  say('d-reason', explain(step.reasons));
  $('d-now').textContent = `Flight ${step.cycle} of ${n}. No checks: ${step.unprotected.toFixed(0)} flights left. `
    + `Failcast: ${stopped ? 'no number' : `${step.predicted.toFixed(0)} flights left`}.`;
  draw(at);
  if (at === n) say('d-end', ending());
}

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
      : `It noticed sensor ${sensor.slice(1)} at flight ${caught.cycle}, ${late ? `${flights(late)} after the start` : 'the first flight of the sabotage'}.`
        + (end.reasons.some(r => r.sensor === sensor) ? ' While a sensor looks wrong, Failcast estimates it from the others.' : ' By the last flight it trusted that sensor again.');
  } else {
    text += `It never noticed ${swap ? 'that this is a different engine' : `the ${noun}`} and ended on ${STATES[end.state]}.`;
    if (end.state === 'TRUST' && Math.abs(Math.round(end.predicted) - truth) >= 10) text += ' This one beats the detector: the answer is wrong and nothing warned you.';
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
  const W = svg.clientWidth, H = svg.clientHeight, L = 30, R = 10, T = 40, B = 36;
  // The truth's label goes on the far side of its marker from the lines.
  const above = e.true_left > trace[n - 1].unprotected;
  const top = Math.ceil(Math.max(e.true_left + (above ? 15 : 0), ...trace.map(s => Math.max(s.unprotected, s.predicted ?? 0))) / 25) * 25;
  const x = c => L + (c - 1) / (n - 1) * (W - L - R), y = v => H - B - v / top * (H - T - B);
  const add = (...a) => svg.appendChild(node(...a));
  const path = (key, cls) => {
    let d = '', pen = 'M';
    for (const s of trace.slice(0, at)) {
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
  add('text', {x: (L + W - R) / 2, y: H - 4, 'text-anchor': 'middle'}, 'Flight number. Height: predicted flights left');
  const halt = stoppedAt(trace.slice(0, at)), caught = noticed(trace.slice(0, at), run);
  const label = (up, text) => add('text', {x: W - R, y: T - up, 'text-anchor': 'end', class: 'd-ink'}, text);
  if (halt) {
    add('rect', {x: x(halt.cycle), y: y(top), width: Math.max(0, x(n) - x(halt.cycle)), height: y(0) - y(top), class: 'd-gap'});
    label(8, `Failcast stopped at flight ${halt.cycle}: no number`);
  } else if (caught) {
    label(8, `Failcast noticed at flight ${caught.cycle}`);
  } else if (at === n) {
    label(8, 'Failcast never noticed');
  }
  if (swap) label(24, 'A different kind of engine from flight 1');
  else if (at >= from) {
    add('line', {x1: x(from), x2: x(from), y1: y(top), y2: y(0), class: 'd-cut'});
    label(24, `Sensor ${sensor.slice(1)} ${KINDS[sabotage].chart(run)} from flight ${from} (dotted line)`);
  }
  path('predicted', 'd-safe');
  path('unprotected', 'd-raw');
  if (at === n) {
    add('circle', {cx: x(n) - 1, cy: y(e.true_left), r: 6, class: 'd-truth'});
    add('text', {x: x(n) - 12, y: y(e.true_left) + (above ? -12 : 18), 'text-anchor': 'end', class: 'd-ink'}, `Truly left: ${e.true_left}`);
  }
}

// Old links have no `sabotage`: they were all freezes.
function fromLink() {
  const query = new URLSearchParams(location.search), bad = [];
  let name = query.get('sabotage') ?? 'freeze';
  if (!Object.hasOwn(DEFAULTS, name)) { bad.push('sabotage'); name = 'freeze'; }
  const chosen = {...DEFAULTS[name]};
  const take = (key, value, ok) => {
    if (!query.has(key)) return;
    if (key in chosen && ok(value)) chosen[key] = value; else bad.push(key);
  };
  take('engine', Number(query.get('engine')), v => !!engineFor(files, {engine: v}));
  take('sensor', query.get('sensor'), v => Object.hasOwn(SPREAD, v));
  if (name !== 'swap') {
    const last = engineFor(files, chosen).cycles.length - 1;
    take('from', Number(query.get('from')), v => Number.isInteger(v) && v >= 2 && v <= last);
    chosen.from = Math.min(chosen.from, last);
  } else take('from', 0, () => false);
  take('size', Number(query.get('size')), v => SIZES[name]?.includes(v));
  if (bad.length) say('d-note', `The link had an invalid or unused ${bad.join(', ')}, so the default is used there.`);
  return chosen;
}

try {
  [files, recordings] = await Promise.all(['demo/engines.json', 'demo/recordings.json'].map(async url => {
    const r = await fetch(url);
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
  for (const s of Object.keys(SPREAD)) $('d-sensor').add(new Option(cap(sensorName(s)), s));
  load(fromLink());
  $('d-form').addEventListener('change', () => {
    stop();
    say('d-note', '');
    sync();
    const max = +$('d-from').max;
    if (kind !== 'swap' && +$('d-from').value > max) {
      $('d-from').value = max;
      say('d-note', `This engine has fewer flights, so the start moved to flight ${max}.`);
    }
    say('d-note', $('d-note').textContent || 'Press Play to run these settings.');
  });
  const runNow = () => { say('d-note', ''); history.replaceState(null, '', link()); play(); };
  $('d-form').addEventListener('submit', event => { event.preventDefault(); runNow(); });
  document.querySelectorAll('[data-kind]').forEach(b => b.addEventListener('click', () => {
    load(DEFAULTS[b.dataset.kind]);
    runNow();
  }));
  $('d-copy').addEventListener('click', async () => {
    if (!$('d-form').reportValidity()) return;
    history.replaceState(null, '', link());
    try {
      await navigator.clipboard.writeText(location.href);
      say('d-copied', 'Link copied.');
    } catch {
      say('d-copied', 'Copying did not work. The address bar has the link.');
    }
  });
  for (const b of document.querySelectorAll('#demo-box button')) b.disabled = false;
  new ResizeObserver(() => run && draw(run.at)).observe($('d-chart'));
  play();
} catch (error) {
  console.error(error);
  say('d-status', 'The demo data did not load. Reload the page.');
}
