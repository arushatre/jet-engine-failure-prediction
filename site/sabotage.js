// The demo maths, and nothing else: one demo engine and a scenario give the body sent to
// /api/predict. demo.js runs it in the browser, scripts/build_demo.py runs it through node.

export const TYPES = ['freeze', 'noise', 'shift', 'unplug', 'swap', 'drift'];
// In spreads: one spread is a sensor's normal flight-to-flight SD on a healthy engine.
// Noise is the SD added, shift the offset, drift the spreads gained per 100 flights.
export const SIZES = {noise: [1, 2, 4], shift: [-4, -2, 2, 4], drift: [-3, 1, 3, 5]};
// Each sensor's flight-to-flight SD while healthy (first 30 flights of every training engine).
export const SPREAD = {s2: 0.2972, s3: 3.958, s4: 3.898, s7: 0.4, s8: 0.03086, s9: 4.164, s11: 0.09974, s12: 0.2986, s13: 0.02946, s14: 3.062, s15: 0.01972, s17: 0.9148, s20: 0.09821, s21: 0.06012};
// The one example per sabotage that has a recording. How each was picked: scripts/build_demo.py.
export const DEFAULTS = {
  freeze: {sabotage: 'freeze', engine: 40, sensor: 's2', from: 110},
  noise: {sabotage: 'noise', engine: 40, sensor: 's2', from: 100, size: 4},
  shift: {sabotage: 'shift', engine: 40, sensor: 's2', from: 100, size: -4},
  unplug: {sabotage: 'unplug', engine: 40, sensor: 's2', from: 110},
  swap: {sabotage: 'swap'},
  drift: {sabotage: 'drift', engine: 12, sensor: 's9', from: 180, size: 3},
};

export const engineFor = (engines, s) =>
  engines.find(e => s.sabotage === 'swap' ? e.set : !e.set && e.unit === s.engine);

// What the model says for the drift example's engine with no drift at all (tests pin it).
export const DRIFT_CLEAN = 104;

export const linkFor = scenario => `?${new URLSearchParams(scenario)}`;

// The three sensors that moved a prediction most, largest first. `cycle` is the engine's age, not a sensor.
export const movers = contributions => Object.entries(contributions.sensors)
  .filter(([name]) => name !== 'cycle').sort(([, a], [, b]) => Math.abs(b) - Math.abs(a)).slice(0, 3);

// The scenario a shared link asks for, and the names of the values it got wrong.
// Old links have no `sabotage`: they were all freezes.
export function parseLink(engines, search) {
  const query = new URLSearchParams(search), bad = [];
  let name = query.get('sabotage') ?? 'freeze';
  if (!Object.hasOwn(DEFAULTS, name)) { bad.push('sabotage'); name = 'freeze'; }
  const chosen = {...DEFAULTS[name]};
  const take = (key, value, ok) => {
    if (!query.has(key)) return;
    if (key in chosen && ok(value)) chosen[key] = value; else bad.push(key);
  };
  take('engine', Number(query.get('engine')), v => !!engineFor(engines, {engine: v}));
  take('sensor', query.get('sensor'), v => Object.hasOwn(SPREAD, v));
  const last = name === 'swap' ? 0 : engineFor(engines, chosen).cycles.length - 1;
  take('from', Number(query.get('from')), v => Number.isInteger(v) && v >= 2 && v <= last);
  if (last) chosen.from = Math.min(chosen.from, last);
  take('size', Number(query.get('size')), v => SIZES[name]?.includes(v));
  return {chosen, bad};
}

// Seeded standard normals (mulberry32 and Box-Muller), so a link repeats its noise exactly.
function normals(seed) {
  const uniform = () => {
    let t = seed = seed + 0x6d2b79f5 | 0;
    t = Math.imul(t ^ t >>> 15, t | 1);
    t ^= t + Math.imul(t ^ t >>> 7, t | 61);
    return ((t ^ t >>> 14) >>> 0) / 2 ** 32;
  };
  return () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
}

const round = v => Math.round(v * 1e4) / 1e4;

export function body(engines, s) {
  const e = engineFor(engines, s), sensors = {...e.sensors};
  if (s.sabotage !== 'swap') {
    const real = e.sensors[s.sensor], unit = SPREAD[s.sensor];
    const noise = normals(e.unit * 100 + Number(s.sensor.slice(1)));
    sensors[s.sensor] = real.map((v, i) => {
      if (e.cycles[i] < s.from) return v;
      switch (s.sabotage) {
        case 'freeze': return real[s.from - 1];
        case 'noise': return round(v + s.size * unit * noise());
        case 'shift': return round(v + s.size * unit);
        case 'drift': return round(v + s.size * unit * (e.cycles[i] - s.from + 1) / 100);
        case 'unplug': return null;
        default: throw new Error(`unknown sabotage ${s.sabotage}`);
      }
    });
  }
  return {cycles: e.cycles, sensors, trace: true, unprotected: true};
}
