// Sabotage demo: freeze one sensor in the browser, ask the live API once, replay its answer.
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
const STATES = {TRUST:'Trust', CAUTION:'Caution', DONT_TRUST:'Do not trust'};
const noticed = (trace, sensor, from) => trace.find(s => s.cycle >= from && s.reasons.some(r => r.sensor === sensor));
// Where the unbroken run of "do not trust" that lasts until now began.
const stoppedAt = steps => steps[steps.findLastIndex(s => s.state !== 'DONT_TRUST') + 1];
const still = matchMedia('(prefers-reduced-motion: reduce)');

let engines, recording, run = null, frame = 0, request = null;

const engine = unit => engines.find(e => e.unit === unit);
const say = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };

function body(e, {sensor, from}) {
  const held = e.sensors[sensor][from - 1];
  const frozen = e.sensors[sensor].map((v, i) => e.cycles[i] >= from ? held : v);
  return {cycles: e.cycles, sensors: {...e.sensors, [sensor]: frozen}, trace: true, unprotected: true};
}

const isDefault = s => ['engine', 'sensor', 'from'].every(k => s[k] === recording.scenario[k]);

function plainError(detail) {
  const list = Array.isArray(detail) ? detail.map(d => d.problem) : [detail];
  return list.join('; ').replace(/Value error, /g, '').replace(/cycle/g, 'flight');
}

async function ask(scenario, signal) {
  let response, json;
  const began = performance.now();
  try {
    response = await fetch('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body(engine(scenario.engine), scenario)),
      signal: AbortSignal.any([signal, AbortSignal.timeout(4000)])});
    json = await response.json();
    if (response.status === 422) return {error: `The API did not accept this input: ${plainError(json.detail)}.`};
    if (response.ok && json.trace?.length) return {reply: json, live: true, ms: Math.round(performance.now() - began)};
  } catch (error) {
    if (signal.aborted) throw error;
    console.warn(error);
  }
  if (isDefault(scenario)) return {reply: recording.reply, live: false};
  return {error: 'The live API did not give a prediction. This scenario needs it; only the default one has a recording. Press Play to try again.'};
}

function fields() {
  return {engine: +$('d-engine').value, sensor: $('d-sensor').value, from: +$('d-from').value};
}

function fit() {
  const last = engine(+$('d-engine').value).cycles.length - 1;
  $('d-from').max = last;
  $('d-hint').textContent = `2 to ${last}`;
}

function clear() {
  cancelAnimationFrame(frame);
  run = null;
  $('d-chart').replaceChildren();
  for (const id of ['d-state', 'd-reason', 'd-now', 'd-end', 'd-meta', 'd-record']) say(id, '');
}

async function play() {
  const scenario = fields();
  request?.abort();
  const {signal} = request = new AbortController();
  clear();
  say('d-status', 'Loading: asking the model…');
  let answer;
  try { answer = await ask(scenario, signal); } catch { return; } // replaced by a newer run
  if (answer.error) return say('d-status', answer.error);
  say('d-status', '');
  const {reply, live, ms} = answer;
  run = {...scenario, reply, e: engine(scenario.engine), at: 1};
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
  const {reply, sensor, from, e} = run, trace = reply.trace, step = trace[at - 1], n = trace.length;
  const caught = noticed(trace, sensor, from);
  const stopped = step.state === 'DONT_TRUST';
  const who = [...new Set(step.reasons.filter(r => r.sensor).map(r => `sensor ${r.sensor.slice(1)}`))].join(', ');
  say('d-state', `State: ${STATES[step.state] ?? step.state}${who && ` (${who})`}`); // announced only when it changes
  $('d-state').dataset.state = step.state;
  say('d-reason', step.reasons.map(r => `${cap(r.sensor ? sensorName(r.sensor) : r.problem)}: `
    + `${r.sensor ? `${r.problem}, ` : ''}${r.detail.replace(/cycle/g, 'flight')}.`).join(' '));
  $('d-now').textContent = `Flight ${step.cycle} of ${n}. No checks: ${step.unprotected.toFixed(0)} flights left. `
    + `Failcast: ${stopped ? 'no number' : `${step.predicted.toFixed(0)} flights left`}.`;
  draw(at);
  if (at < n) return;
  const truth = e.true_left;
  const off = v => { const d = Math.round(v) - truth; return d ? `${flights(Math.abs(d))} too ${d > 0 ? 'high' : 'low'}` : 'the same as the truth'; };
  let text = `It really had ${flights(truth)} left after flight ${n}. No checks said ${Math.round(step.unprotected)}: ${off(step.unprotected)}. `;
  if (!stopped) {
    text += `Failcast said ${Math.round(step.predicted)}: ${off(step.predicted)}. ` + (caught
      ? `It noticed sensor ${sensor.slice(1)} at flight ${caught.cycle}. While a sensor looks wrong, Failcast estimates it from the others.`
      : 'It did not notice this freeze.');
  } else {
    const last = trace.findLast(s => s.predicted !== null);
    text += 'Failcast gave no number.';
    if (last) {
      const then = truth + n - last.cycle, d = Math.round(last.predicted) - then;
      text += ` Its last one, at flight ${last.cycle}, was ${Math.round(last.predicted)} when ${then} were left`
        + (d ? ` (${Math.abs(d)} too ${d > 0 ? 'high' : 'low'}).` : '.')
        + (then > 125 ? ' The model never counts above 125.' : '');
    }
  }
  say('d-end', text);
}

function node(tag, attrs, text) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== undefined) el.textContent = text;
  return el;
}

function draw(at) {
  const svg = $('d-chart'), {reply, from, sensor, e} = run, trace = reply.trace, n = trace.length;
  const W = svg.clientWidth, H = svg.clientHeight, L = 30, R = 10, T = 40, B = 36;
  const top = Math.ceil(Math.max(e.true_left, ...trace.map(s => s.unprotected)) / 25) * 25;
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
  const stop = stoppedAt(trace.slice(0, at)), caught = noticed(trace.slice(0, at), sensor, from);
  if (stop) {
    add('rect', {x: x(stop.cycle), y: y(top), width: Math.max(0, x(n) - x(stop.cycle)), height: y(0) - y(top), class: 'd-gap'});
    add('text', {x: W - R, y: T - 8, 'text-anchor': 'end', class: 'd-ink'}, `Failcast stopped at flight ${stop.cycle}: no number`);
  } else if (caught) {
    add('text', {x: W - R, y: T - 8, 'text-anchor': 'end', class: 'd-ink'}, `Failcast noticed at flight ${caught.cycle}`);
  }
  if (at >= from) {
    add('line', {x1: x(from), x2: x(from), y1: y(top), y2: y(0), class: 'd-cut'});
    add('text', {x: W - R, y: T - 24, 'text-anchor': 'end', class: 'd-ink'}, `Sensor ${sensor.slice(1)} frozen from flight ${from} (dotted line)`);
  }
  path('predicted', 'd-safe');
  path('unprotected', 'd-raw');
  if (at === n) {
    add('circle', {cx: x(n) - 1, cy: y(e.true_left), r: 6, class: 'd-truth'});
    add('text', {x: x(n) - 12, y: y(e.true_left) + 18, 'text-anchor': 'end', class: 'd-ink'}, `Truly left: ${e.true_left}`);
  }
}

function fromLink() {
  const query = new URLSearchParams(location.search), chosen = {...recording.scenario}, bad = [];
  const take = (key, value, ok) => {
    if (!query.has(key)) return;
    if (ok(value)) chosen[key] = value; else bad.push(key);
  };
  take('engine', Number(query.get('engine')), v => !!engine(v));
  take('sensor', query.get('sensor'), v => Object.hasOwn(engines[0].sensors, v));
  take('from', Number(query.get('from')), v => Number.isInteger(v) && v >= 2 && v < engine(chosen.engine).cycles.length);
  chosen.from = Math.min(chosen.from, engine(chosen.engine).cycles.length - 1);
  if (bad.length) say('d-note', `The link had an invalid ${bad.join(', ')}, so the default is used there.`);
  return chosen;
}

try {
  const [a, b] = await Promise.all(['demo/engines.json', 'demo/recording.json'].map(async url => {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: ${r.status}`);
    return r.json();
  }));
  engines = a; recording = b;
  for (const e of engines) $('d-engine').add(new Option(`Engine ${e.unit} (${flights(e.cycles.length)} recorded)`, e.unit));
  for (const s of Object.keys(engines[0].sensors)) $('d-sensor').add(new Option(cap(sensorName(s)), s));
  const start = fromLink();
  $('d-engine').value = start.engine; $('d-sensor').value = start.sensor; $('d-from').value = start.from;
  fit();
  $('d-form').addEventListener('change', () => {
    request?.abort();
    clear();
    say('d-status', '');
    say('d-note', '');
    fit();
    const max = +$('d-from').max;
    if (+$('d-from').value > max) {
      $('d-from').value = max;
      say('d-note', `This engine has fewer flights, so the start moved to flight ${max}.`);
    }
    say('d-note', $('d-note').textContent || 'Press Play to run these settings.');
  });
  $('d-form').addEventListener('submit', event => {
    event.preventDefault();
    say('d-note', '');
    history.replaceState(null, '', `?${new URLSearchParams(fields())}`);
    play();
  });
  $('d-play').disabled = false;
  new ResizeObserver(() => run && draw(run.at)).observe($('d-chart'));
  play();
} catch (error) {
  console.error(error);
  say('d-status', 'The demo data did not load. Reload the page.');
}
