// The real failure model and the real trust check, run in the browser so they can answer while you
// draw. The same rules as game/lie.py; tests/test_game.py checks that both give the same numbers.
const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

export function readModel(buffer) {
  const [trees, leaves] = new Uint32Array(buffer, 0, 2), splits = leaves - trees;
  let at = 8;
  const take = (Kind, length) => {
    const part = new Kind(buffer, at, length);
    at += part.byteLength;
    return part;
  };
  return {trees, threshold: take(Float64Array, splits), leaf: take(Float64Array, leaves),
    sizes: take(Uint32Array, trees), left: take(Int16Array, splits),
    right: take(Int16Array, splits), feature: take(Uint8Array, splits)};
}

function predict(m, x) {
  let total = 0;
  for (let t = 0, split = 0, leaf = 0; t < m.trees; t++) {
    let node = 0;
    while (node >= 0) {
      const k = split + node;
      node = x[m.feature[k]] <= m.threshold[k] ? m.left[k] : m.right[k];
    }
    total += m.leaf[leaf + ~node];
    leaf += m.sizes[t];
    split += m.sizes[t] - 1;
  }
  return total;
}

function invert(a) {
  const n = a.length, m = a.map((row, i) => [...row, ...row.map((_, j) => +(i === j))]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r][c]) > Math.abs(m[p][c])) p = r;
    [m[c], m[p]] = [m[p], m[c]];
    const d = m[c][c];
    for (let j = 0; j < 2 * n; j++) m[c][j] /= d;
    for (let r = 0; r < n; r++) {
      const f = m[r][c];
      if (r !== c && f) for (let j = 0; j < 2 * n; j++) m[r][j] -= f * m[c][j];
    }
  }
  return m.map(row => row.slice(n));
}

// Heights of a line as text, 64 steps, and back. null is a flight nobody drew on.
export const write = (lines, {low, high}) => lines.map(line => line.map(v => v == null ? "."
  : LETTERS[Math.min(63, Math.max(0, Math.round((v - low) / (high - low) * 63)))]).join("")).join("~");

export function read(text, pens, {low, high, flights}) {
  const parts = String(text).split("~");
  if (parts.length !== pens || parts.some(p => p.length !== flights || /[^\w.-]/.test(p))) return null;
  return parts.map(p => [...p].map(c => c === "." ? null : low + LETTERS.indexOf(c) * (high - low) / 63));
}

// tougher is version 2 of the check (game/tougher.py), or null for version 1.
export function openRound(rules, model, engine, tougher = null) {
  const {sensors, window: W, flights: F, check} = rules, S = sensors.length;
  const raw = engine.raw, N = raw.length, {limits} = check, inverse = check.inverse ??= invert(check.normal.cov);
  const members = rules.pens[engine.pens].map(p => p.flatMap(g => rules.groups[g].map(s => sensors.indexOf(s))));
  const shown = members.map(m => {
    const size = m.reduce((a, s) => a + rules.load[s] ** 2, 0);
    return raw.map(row => m.reduce((a, s) =>
      a + ((row[s] - check.mean[s]) / check.scale[s] - rules.new[s]) * rules.load[s], 0) / size);
  });
  const half = rules.smooth >> 1;
  const trend = shown.map(row => row.map((_, i) => {
    const near = row.slice(Math.max(0, i - half), i + half + 1);
    return near.reduce((a, b) => a + b) / near.length;
  }));

  function readings(lines) {
    const out = raw.map(row => [...row]);
    lines.forEach((line, p) => line.forEach((v, f) => {
      const i = N - F + f;
      if (v != null) for (const s of members[p])
        out[i][s] += (v - trend[p][i]) * rules.load[s] * check.scale[s];
    }));
    return out;
  }

  function believe(x) {
    const f = new Float64Array(4 * S + 1), last = N - 1, first = N - W, mid = engine.last - (W - 1) / 2;
    for (let s = 0; s < S; s++) {
      let sum = 0, square = 0, tilt = 0, spread = 0;
      for (let i = first; i <= last; i++) sum += x[i][s];
      const mean = sum / W;
      for (let i = first; i <= last; i++) {
        const t = engine.last - last + i - mid;
        square += (x[i][s] - mean) ** 2;
        tilt += t * (x[i][s] - mean);
        spread += t * t;
      }
      f[s] = x[last][s];
      f[S + s] = mean;
      f[2 * S + s] = Math.sqrt(square / (W - 1));
      f[3 * S + s] = tilt / spread;
    }
    f[4 * S] = engine.last;
    return Math.min(rules.cap, Math.max(0, predict(model, f)));
  }

  // How far over its limit each check is, per faked flight and sensor. Over 1 is caught.
  function suspect(x) {
    const z = x.map(row => row.map((v, s) => (v - check.mean[s]) / check.scale[s]));
    const run = Array(S).fill(0), found = [];
    for (let i = 0; i < N; i++) {
      for (let s = 0; s < S; s++) run[s] = i && x[i][s] === x[i - 1][s] ? run[s] + 1 : 1;
      if (i < N - F) continue;
      const gap = check.normal.mean.map((m, s) => {
        let sum = 0;
        for (let k = i - 19; k <= i; k++) sum += z[k][s];
        return sum / 20 - m;
      });
      let distance = 0;
      const odd = [], by = gap.map((g, s) => {
        let pull = 0, sum = 0, square = 0;
        for (let k = 0; k < S; k++) pull += gap[k] * inverse[k][s];
        distance += g * pull;
        odd.push(pull * rules.load[s] > 0);  // looks more worn than the other sensors imply
        for (let k = i - 9; k <= i; k++) sum += z[k][s];
        for (let k = i - 9; k <= i; k++) square += (z[k][s] - sum / 10) ** 2;
        return {drift: Math.abs(pull) / Math.sqrt(inverse[s][s]) / limits.drift,
          noisy: Math.sqrt(square / 9) / check.noise[s] / limits.noisy,
          frozen: run[s] / check.longest_repeat[s] / limits.frozen};
      });
      const unfamiliar = distance / S / limits.unfamiliar;
      let worst = {score: unfamiliar, why: "unfamiliar", pen: null};
      by.forEach((scores, s) => {
        for (const why in scores) if (scores[why] > worst.score) {
          worst = {score: scores[why], why, worn: odd[s], pen: members.findIndex(m => m.includes(s))};
        }
      });
      const top = why => Math.max(...by.map(b => b[why]));
      found.push(tougher ? again(z, i, [top("drift"), top("noisy"), unfamiliar], worst) : worst);
    }
    return found;
  }

  // Version 2: a small trained formula over the first check's scores and how each group wore.
  const groups = Object.values(rules.groups).map(g => g.map(s => sensors.indexOf(s)));
  function again(z, i, first, worst) {
    const wear = groups.map(m => {
      const size = m.reduce((a, s) => a + rules.load[s] ** 2, 0);
      const upTo = (end, flights) => {
        let sum = 0;
        for (let k = end - flights + 1; k <= end; k++) for (const s of m) sum += (z[k][s] - rules.new[s]) * rules.load[s];
        return sum / size / flights;
      };
      return {level: upTo(i, 20), changes: [15, 35].map(b => upTo(i, 10) - upTo(i - b, 10))};
    });
    const {mean, sd, weights, intercept, limit} = tougher;
    const x = [...wear.map(w => w.level), ...wear.map(w => w.changes[0]), ...wear.map(w => w.changes[1]), ...first]
      .map((v, k) => (v - mean[k]) / sd[k]);
    const odds = skip => {
      const y = x.map((v, k) => skip.includes(k) ? 0 : v);
      let total = intercept, at = y.length;
      y.forEach((v, k) => { total += v * weights[k]; });
      for (let a = 0; a < y.length; a++) for (let b = a; b < y.length; b++) total += y[a] * y[b] * weights[at++];
      return total;
    };
    // The reason is whatever, put back to normal, would calm it the most.
    const all = odds([]), reasons = [{skip: [12, 13, 14], ...worst}];
    groups.forEach((m, g) => {
      const pen = members.findIndex(p => p.includes(m[0])), rest = wear.filter((_, k) => k !== g);
      const change = wear[g].changes[1];
      reasons.push({skip: [4 + g, 8 + g], why: change < 0 ? "healed" : x[8 + g] < 0 ? "still" : "fast", pen},
        {skip: [g], why: "level", worn: wear[g].level > rest.reduce((a, w) => a + w.level, 0) / rest.length, pen});
    });
    const {skip, ...reason} = reasons.reduce((a, b) => odds(b.skip) < odds(a.skip) ? b : a);
    return {...reason, score: 1 / (1 + Math.exp(-all)) / limit};
  }

  return {engine, members, shown, trend, judge(lines) {
    const x = readings(lines), flights = suspect(x), belief = believe(x);
    const worst = flights.reduce((a, b, i) => b.score > a.score ? {...b, flight: i} : a, {score: -1});
    return {belief, flights, worst, caught: worst.score > 1, healthy: belief >= rules.healthy,
      fooled: belief >= rules.healthy && worst.score <= 1};
  }};
}
