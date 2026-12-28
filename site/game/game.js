// "Can you fool it?": draw, scan, reveal. Every number shown comes from judge.js.
import {openRound, read, readModel, write} from "./judge.js";

const $ = id => document.getElementById(id), game = $("game");
const calm = matchMedia("(prefers-reduced-motion:reduce)");
const NAMES = {heat: "Heat", pressure: "Pressure", spin: "Spin", cooling: "Cooling"};
const FALLS = ["pressure", "cooling"];  // these gauges drop as an engine wears out
const HISTORY = 30, INK = "#10222f", HOT = "#c92f1b";
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const saved = {
  get(key, or) { try { return JSON.parse(localStorage.getItem("fool-" + key)) ?? or; } catch { return or; } },
  set(key, value) { try { localStorage.setItem("fool-" + key, JSON.stringify(value)); } catch {} },
};

let rules, model, tougher, round, honest, verdict, lines, strips = [], state = "asleep", mode = {}, dare = null;
let blamed = null, clock = 0, limit = 0, untimed = false, active = null, scan = null, asked = 0, failed = false;

/* The eye */
const eye = {lid: 1, tilt: 0, x: 0, y: 0, heat: 0, spin: 0, speed: 0, want: {lid: 1, tilt: 0, x: 0, y: 0}};
$("lie-blades").innerHTML = Array.from({length: 18}, (_, i) =>
  `<path transform="rotate(${i * 20})" d="M-3-24C-9-44-6-62 6-79L17-77C8-60 6-44 5-24Z"/>`).join("");
$("lie-burst").innerHTML = Array.from({length: 10}, (_, i) =>  // the same blades, thrown across the sky on a win
  `<path transform="rotate(${i * 36})" d="M0 0C14-12 34-40 20-104L62-94C62-44 34-10 0 0Z"/>`).join("");
const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
const SKY = [165, 216, 243], WARN = [255, 205, 96], ALARM = [255, 122, 98], CLEAR = [134, 226, 160];

function drawEye(dt) {
  const ease = calm.matches ? 1 : 1 - Math.exp(-dt / 90), w = eye.want;
  for (const k of ["lid", "tilt", "x", "y"]) eye[k] += (w[k] - eye[k]) * ease;
  const heat = scan?.heat ?? (verdict && state !== "asleep" ? heatOf(verdict.worst) : 0);
  eye.heat += (heat - eye.heat) * ease;
  const sky = state === "won" ? CLEAR : state === "lost" && verdict.caught ? ALARM : eye.heat < .5 ? mix(SKY, WARN, eye.heat * 2) : mix(WARN, ALARM, eye.heat * 2 - 1);
  game.style.setProperty("--sky", `rgb(${sky})`);
  game.style.setProperty("--heat", eye.heat.toFixed(3));
  $("lie-meter").classList.toggle("hot", heat > .5);
  if (!calm.matches) {
    const speed = {asleep: 0, ready: .02, drawing: .06 + .2 * eye.heat, scanning: .3, won: .25}[state] ?? 0;
    eye.speed += (speed - eye.speed) * (1 - Math.exp(-dt / 400));
    eye.spin = (eye.spin + eye.speed * dt) % 360;
  }
  const look = `translate(${eye.x * 24} ${eye.y * 20})`;  // blades and hub look the same way, as one iris
  $("lie-blades").setAttribute("transform", `${look} rotate(${eye.spin})`);
  $("lie-pupil").setAttribute("transform", `${look} scale(${1.15 - .35 * eye.heat})`);
  const top = -86 + 86 * eye.lid, low = 86 - 60 * eye.lid, t = eye.tilt * 26;
  $("lie-top").setAttribute("d", `M-100-110H100V${top - t}Q0 ${top + 26 * (1 - eye.lid) + 26 * eye.lid} -100 ${top - t}Z`);
  $("lie-low").setAttribute("d", `M-100 110H100V${low}Q0 ${low + 22} -100 ${low}Z`);
}

// Half way is the check's real limit, where a lie is caught. The other half shows how far over it is.
const heatOf = ({score}) => score <= 1 ? clamp((score - honest.worst.score) / (1 - honest.worst.score), 0, 1) / 2
  : Math.min(1, .5 + (score - 1) / 4);

/* The strips */
const flipped = strip => FALLS.includes(strip.group);
const spot = (strip, v) => {
  const t = (v - rules.low) / (rules.high - rules.low);
  return (flipped(strip) ? t : 1 - t) * strip.tall;
};
const across = (strip, flight) => strip.wide * (.4 + .6 * (flight + .5) / rules.flights);

function buildStrips() {
  const pens = rules.pens[round.engine.pens];
  game.style.setProperty("--tall", `${{2: 190, 3: 134, 4: 104}[pens.length]}px`);
  game.style.setProperty("--tall-phone", `${{2: 124, 3: 79, 4: 59}[pens.length] + (saved.get("played") || dare ? 0 : 20)}px`);
  strips = pens.map(([group], pen) => {
    const box = document.createElement("div"), name = document.createElement("b");
    const canvas = document.createElement("canvas"), pad = document.createElement("div");
    box.className = FALLS.includes(group) ? "lie-strip falls" : "lie-strip";
    name.textContent = NAMES[group];
    pad.className = "lie-pad";
    pad.tabIndex = 0;
    Object.entries({role: "slider", "aria-label": `${NAMES[group]} line. Up and down move it, left and right tilt it.`,
      "aria-valuemin": 0, "aria-valuemax": 100}).forEach(([k, v]) => pad.setAttribute(k, v));
    box.append(canvas, name, pad);
    const strip = {box, canvas, name, pad, group, pen, tip: null, level: null, slope: 0};
    pad.addEventListener("pointerdown", e => begin(e, strip));
    pad.addEventListener("pointermove", e => move(e, strip));
    for (const end of ["pointerup", "pointercancel"]) pad.addEventListener(end, e => { if (e.pointerId === strip.id) finish(strip); });
    pad.addEventListener("keydown", e => keys(e, strip));
    describe(strip);
    return strip;
  });
  $("lie-strips").replaceChildren(...strips.map(s => s.box));
  measure();
}

function measure() {
  for (const s of strips) {
    const r = s.box.getBoundingClientRect(), d = Math.min(3, devicePixelRatio || 1);
    Object.assign(s, {wide: r.width, tall: r.height, d});
    s.canvas.width = r.width * d;
    s.canvas.height = r.height * d;
  }
}

function describe(s) {
  const line = lines[s.pen], drawn = line.filter(v => v != null);
  const v = drawn.length ? drawn.reduce((a, b) => a + b) / drawn.length : round.trend[s.pen].at(-1);
  s.pad.setAttribute("aria-valuenow", Math.round(clamp((v - rules.low) / (rules.high - rules.low), 0, 1) * 100));
  s.pad.setAttribute("aria-valuetext", drawn.length ? `drawn, ${v < .3 ? "looks new" : v < .6 ? "looks worn" : "looks close to failing"}`
    : "not redrawn, looks close to failing");
}

function paint(s, now) {
  const c = s.canvas.getContext("2d"), F = rules.flights, N = round.trend[s.pen].length;
  const {wide, tall} = s, over = state === "won" || state === "lost";
  c.setTransform(s.d, 0, 0, s.d, 0, 0);
  c.clearRect(0, 0, wide, tall);
  c.lineJoin = c.lineCap = "round";
  c.fillStyle = "#eef4f8";
  c.fillRect(wide * .4, 0, wide * .6, tall);
  c.fillStyle = "#c9d6df";
  for (let f = 0; f <= F; f += 5) c.fillRect(across(s, f - .5), tall - 5, 1, 5);
  const path = (points, color, width, dash = []) => {
    if (points.length < 2) return;
    c.beginPath();
    c.moveTo(...points[0]);
    for (let i = 1; i < points.length - 1; i++) {
      const [x, y] = points[i], [u, v] = points[i + 1];
      c.quadraticCurveTo(x, y, (x + u) / 2, (y + v) / 2);
    }
    c.lineTo(...points.at(-1));
    c.setLineDash(dash);
    c.strokeStyle = color;
    c.lineWidth = width;
    c.stroke();
    c.setLineDash([]);
  };
  const shown = round.shown[s.pen], trend = round.trend[s.pen], line = lines[s.pen];
  const past = Array.from({length: HISTORY + 1}, (_, i) =>
    [i / HISTORY * across(s, 0), spot(s, shown[N - F - HISTORY + i])]);
  const real = Array.from({length: F}, (_, f) => [across(s, f), spot(s, shown[N - F + f])]);
  path(past, INK, 1.6);
  const touched = line.some(v => v != null);
  path(real, touched && !over ? "#c92f1b99" : HOT, over ? 2.5 : 1.6, over ? [6, 5] : []);
  if (dare?.lines && over) path(dare.lines[s.pen].flatMap((v, f) => v == null ? [] : [[across(s, f), spot(s, v)]]), "#5b7688", 2, [2, 5]);
  for (let f = 0, run = []; f <= F; f++) {
    if (f < F && line[f] != null) { run.push(f); continue; }
    if (run.length) {
      path(run.map(k => [across(s, k), spot(s, line[k] + shown[N - F + k] - trend[N - F + k])]), "#10222f66", 1.2);
      const points = run.map(k => [across(s, k), spot(s, line[k])]);
      if (s.tip && active === s && Math.abs(s.tip[0] - across(s, s.last)) < 12) {
        if (s.last === run.at(-1)) points.push(s.tip); else if (s.last === run[0]) points.unshift(s.tip);
      }
      path(points, INK, 4);
    }
    run = [];
  }
  if (state === "ready" && !dare && s.pen === 0 && !touched && !calm.matches && now - asked < 9000) {
    // Show the gesture, never an answer: a wave like this one is caught.
    const t = clamp((now - asked) % 2200 / 1300, 0, 1), x = k => Math.min(across(s, k * (F - 1)), wide - 11);
    const y = k => spot(s, trend[N - F - 1]) - Math.sin(k * 9) * tall * .17;
    c.globalAlpha = .4;
    path(Array.from({length: Math.ceil(t * 24) + 1}, (_, k) => [x(Math.min(t, k / 24)), y(Math.min(t, k / 24))]), INK, 4);
    c.globalAlpha = 1;
    c.beginPath();
    c.arc(x(t), y(t), 9, 0, 7);
    c.fillStyle = INK;
    c.fill();
  }
  if (scan && !over) {
    c.fillStyle = scan.held ? HOT : INK;
    c.fillRect(across(s, scan.at) - 1.5, 0, 3, tall);
  }
  if ((over || scan?.held) && verdict.caught && (verdict.worst.pen === s.pen || verdict.worst.pen === null)) {
    const f = verdict.worst.flight, v = line[f] ?? trend[N - F + f];
    c.beginPath();
    c.arc(clamp(across(s, f), 16, wide - 16), clamp(spot(s, v), 16, tall - 16), 13, 0, 7);
    c.strokeStyle = HOT;
    c.lineWidth = 4;
    c.stroke();
  }
}

/* Drawing */
function place(e, s) {
  const r = s.box.getBoundingClientRect(), F = rules.flights;
  const x = e.clientX - r.left, y = clamp(e.clientY - r.top, 0, r.height), t = y / r.height;
  return {flight: clamp(Math.floor((x / r.width - .4) / .6 * F), 0, F - 1), tip: [clamp(x, r.width * .4, r.width), y],
    v: rules.low + (flipped(s) ? t : 1 - t) * (rules.high - rules.low)};
}

function start() {
  if (state !== "ready") return;
  state = "drawing";
  clock = performance.now();
  $("lie-send").disabled = false;
  $("lie-untimed").hidden = true;
  $("lie-over").hidden = false;
}

function begin(e, s) {
  if (!["ready", "drawing"].includes(state) || active || e.button) return;
  e.preventDefault();
  s.pad.setPointerCapture(e.pointerId);
  active = s;
  const at = place(e, s);
  Object.assign(s, {last: at.flight, value: at.v, tip: at.tip, id: e.pointerId});
  lines[s.pen][at.flight] = at.v;
  start();
  react();
}

function move(e, s) {
  if (active !== s || e.pointerId !== s.id || state !== "drawing") return;
  for (const one of e.getCoalescedEvents?.() ?? [e]) {
    const at = place(one, s), step = Math.sign(at.flight - s.last), far = Math.abs(at.flight - s.last);
    for (let k = 1; k <= far; k++) lines[s.pen][s.last + k * step] = s.value + (at.v - s.value) * k / far;
    if (!far) lines[s.pen][at.flight] = at.v;
    Object.assign(s, {last: at.flight, value: at.v, tip: at.tip});
  }
  react();
}

function finish(s) {
  if (active !== s) return;
  active = s.tip = null;
  describe(s);
}

function keys(e, s) {
  const by = {ArrowUp: [1, 0], ArrowDown: [-1, 0], ArrowRight: [0, 1], ArrowLeft: [0, -1]}[e.key];
  if (!by || !["ready", "drawing"].includes(state)) return;
  e.preventDefault();
  const sign = flipped(s) ? -1 : 1;
  s.level ??= round.trend[s.pen].at(-1);
  s.level = clamp(s.level + by[0] * sign * .05, rules.low, rules.high);
  s.slope = clamp(s.slope + by[1] * sign * .05, -1, 1);
  lines[s.pen] = lines[s.pen].map((_, f) => clamp(s.level + s.slope * (f / (rules.flights - 1) - .5), rules.low, rules.high));
  start();
  react();
  describe(s);
}

/* What the AI makes of it. Judged as it would be sent, so nothing changes at the end. */
const asSent = () => read(write(lines, rules), lines.length, rules);
const flightsLeft = v => Math.floor(v);  // so 29.9 never reads as the 30 it has to reach

function react() {
  if (!model) return;
  verdict = round.judge(asSent());
  const hot = state === "drawing" && verdict.worst.score > 1;
  if (hot && !wasHot) buzz(25);
  wasHot = hot;
  const next = state === "drawing" ? unmatched() : -1;
  blamed = next >= 0 ? next : state === "drawing" && verdict.worst.score > .9 ? verdict.worst.pen : null;
  strips.forEach((s, p) => {
    s.box.classList.toggle("odd", blamed === p);
    s.name.dataset.note = next >= 0 ? " still looks bad" : " looks off";
  });
  $("lie-send").classList.toggle("part", lines.some(line => line.every(v => v == null)));
  $("lie-goal").textContent = state === "scanning" ? "\u00a0" : !verdict.healthy ? `Get it to ${rules.healthy}.` : hot ? "Now calm it down." : "Good. Send it!";
  $("lie-left").textContent = flightsLeft(verdict.belief);
  say(voice());
  $("lie-meter").setAttribute("aria-valuenow", Math.round(heatOf(verdict.worst) * 100));
  $("lie-meter").setAttribute("aria-valuetext", verdict.caught ? "over the line, it would catch you" : "under the line");
}

function complaint(past) {
  const {why, pen, worn} = verdict.worst, name = pen == null ? "" : NAMES[strips[pen].group];
  if (why === "healed") return past ? `${name} got better, and engines never heal.` : `${name} got better? Engines never heal.`;
  if (why === "still") return past ? `${name} hardly aged, and every engine ages.` : `${name} hardly aged. Everything ages.`;
  if (why === "fast") return `${name} ${past ? "aged" : "is aging"} too fast.`;
  if (why === "unfamiliar") return past ? "Together, those gauges look like no engine it has ever seen." : "I've never seen an engine do that.";
  if (why === "noisy") return past ? `${name} jumped too sharply.` : `${name} just jumped. Why?`;
  if (why === "frozen") return past ? `${name} stopped moving, and real gauges never do.` : `${name} stopped moving.`;
  const how = worn ? "worn" : "healthy";
  const rest = strips.length > 2 ? "the other gauges" : NAMES[strips[1 - pen].group];
  return `${name} ${past ? "looked" : "looks"} too ${how} next to ${rest}.`;
}

function voice() {
  if (state === "ready") return boss() ? "I’ve seen better lies than yours." : "This one is nearly finished.";
  const blank = unmatched();
  if (blank >= 0) return `If ${NAMES[strips[lines.findIndex(line => line.some(v => v != null))].group]} is fine, why is ${NAMES[strips[blank].group]} failing?`;
  if (verdict.worst.score > 1) return complaint();
  if (heatOf(verdict.worst) > .3) return `Hmm. ${complaint()}`;
  return verdict.healthy ? "Looks healthy to me." : verdict.belief > honest.belief + 6 ? "Maybe it isn't so bad…" : "Still looks worn out.";
}

// The next gauge nobody has touched, once the ones already drawn make it stand out.
const wear = pen => {
  const real = round.trend[pen].slice(-rules.flights);
  return lines[pen].reduce((sum, v, f) => sum + (v ?? real[f]), 0) / rules.flights;
};
const unmatched = () => {
  if (heatOf(verdict.worst) <= .3 || ["noisy", "frozen"].includes(verdict.worst.why)) return -1;
  const blank = lines.findIndex(line => line.every(v => v == null)), done = lines.findIndex(line => line.some(v => v != null));
  return blank >= 0 && done >= 0 && wear(done) < wear(blank) ? blank : -1;  // only if the drawn one does look better
};

const boss = () => round.engine.engine === rules.boss;

/* Sound, off until asked for: an engine note that climbs with the suspicion, and a sting at the end. */
let audio = null, hum = null, wasHot = false;
const buzz = pattern => { if (!calm.matches) navigator.vibrate?.(pattern); };
function sound(on) {
  $("lie-sound").setAttribute("aria-pressed", on);
  saved.set("sound", on);
  if (!on) return audio?.suspend();
  if (!audio) {
    audio = new AudioContext();
    hum = {gain: audio.createGain(), note: audio.createOscillator(), soft: audio.createBiquadFilter()};
    hum.note.type = "sawtooth";
    hum.soft.frequency.value = 420;
    hum.gain.gain.value = 0;
    hum.note.connect(hum.soft).connect(hum.gain).connect(audio.destination);
    hum.note.start();
  }
  audio.resume();
}
function tune() {
  if (audio?.state !== "running") return;
  const at = audio.currentTime, live = !document.hidden && (state === "drawing" || state === "scanning");
  hum.note.frequency.setTargetAtTime(55 + 110 * eye.heat, at, .06);
  hum.gain.gain.setTargetAtTime(live ? .05 + .05 * eye.heat : 0, at, .08);
}
function sting(notes) {
  if (audio?.state !== "running") return;
  notes.forEach((pitch, i) => {
    const note = audio.createOscillator(), gain = audio.createGain(), at = audio.currentTime + i * .13;
    note.type = "triangle";
    note.frequency.value = pitch;
    gain.gain.setValueAtTime(.16, at);
    gain.gain.exponentialRampToValueAtTime(.001, at + .35);
    note.connect(gain).connect(audio.destination);
    note.start(at);
    note.stop(at + .36);
  });
}

let spoken = "";
function say(text) {
  if (text !== spoken) $("lie-voice").textContent = spoken = text;
}

/* The end of a round */
function send() {
  if (state !== "drawing") return;
  if (active) finish(active);
  state = "scanning";
  react();
  strips.forEach(s => { s.box.classList.remove("odd"); s.pad.tabIndex = -1; });
  $("lie-foot").classList.add("off");
  say("Let me check every flight…");
  scan = {at: 0, heat: 0, began: performance.now(), stop: verdict.caught ? verdict.worst.flight : rules.flights - 1};
}

function stepScan(now) {
  const gone = (now - scan.began) / (calm.matches ? 300 : 900 + 1500 * scan.stop / rules.flights);
  scan.at = scan.stop * clamp(gone, 0, 1);
  scan.heat = heatOf(verdict.flights[Math.floor(scan.at)]);
  if (gone < 1) return;
  if (!verdict.caught) return reveal();
  if (!scan.held) {  // a beat on the flight that gave it away
    scan.held = now;
    say("Wait.");
    buzz(60);
  }
  if (now - scan.held > 700) reveal();
}

function reveal() {
  const {caught, fooled, belief} = verdict, said = flightsLeft(belief), left = round.engine.left;
  state = fooled ? "won" : "lost";
  scan = null;
  game.classList.toggle("caught", caught);
  game.classList.add("over");
  measure();
  buzz(fooled ? [30, 40, 30, 40, 90] : 140);
  sting(fooled ? [392, 523, 659, 784] : caught ? [196, 139] : [220, 208]);
  if (fooled) {  // blades burst from the eye
    const face = $("lie-eye").getBoundingClientRect(), box = game.getBoundingClientRect();
    game.style.setProperty("--eye-x", `${face.left + face.width / 2 - box.left}px`);
    game.style.setProperty("--eye-y", `${face.top + face.height / 2 - box.top}px`);
    game.classList.add("won");
  }
  say(caught ? "Nice try." : fooled ? "Cleared to fly." : "Not buying it.");
  $("lie-title").textContent = caught ? "Caught." : fooled ? "It believed you." : "Not convinced.";
  $("lie-why").textContent = caught ? complaint(true)
    : fooled ? `${verdict.worst.score > .9 ? "You only just got away with it." : "You hid it."} This simulated engine really failed ${left} flights later.`
      : `You weren't caught, but it still expects trouble. It has to say ${rules.healthy} or more.`;
  $("lie-says").textContent = caught ? "Your story" : "The AI said";
  $("lie-said").textContent = said;
  $("lie-true").textContent = left;
  $("lie-end").hidden = false;
  $("lie-foot").hidden = true;
  $("lie-friend").hidden = !dare;
  $("lie-tabs").hidden = false;
  if (dare) $("lie-friend").textContent = versus(dare.verdict, verdict);
  const wins = saved.get("wins", {}), id = round.engine.engine;
  if (fooled) {
    wins[id] = Math.max(wins[id] ?? 0, said);
    saved.set("wins", wins);
  }
  $("lie-best").textContent = wins[id] ?? "";
  $("lie-best").parentNode.hidden = !wins[id];
  saved.set("played", true);
  const next = mode.level != null && fooled && mode.level < rules.ladder.length;
  $("lie-next").textContent = !next ? "Try again" : mode.level + 1 === rules.ladder.length ? "Face the boss" : "Next engine";
  $("lie-next").onclick = () => next ? play({level: mode.level + 1}) : play(mode, dare);
  tabs();
  $("lie-title").focus({preventScroll: true});
  $("lie-goal").textContent = "";
  if (matchMedia("(max-width:900px)").matches) game.scrollIntoView({behavior: calm.matches ? "auto" : "smooth"});
  keep(id, fooled, turn);
}

/* The server judges the lie again and keeps it, with nothing about who sent it. */
async function keep(engine, fooled, mine) {
  let kept = false;
  try {
    const reply = await fetch("api/lie", {method: "POST", keepalive: true, headers: {"Content-Type": "application/json"},
      body: JSON.stringify({engine, lie: write(lines, rules)})});
    kept = (await reply.json()).saved === true;
  } catch {}
  if (mine !== turn) return;
  $("lie-sent").textContent = !kept ? fooled ? "This lie wasn’t saved, but the win is yours." : ""
    : fooled ? "Your lie is saved, ready to train the next version." : "Saved, without your name.";
}

function versus(theirs, mine) {
  const them = flightsLeft(theirs.belief), me = flightsLeft(mine.belief);
  if (!mine.fooled) return theirs.fooled ? `Your friend got ${them} past it. They win this one.` : "Neither of you fooled it.";
  if (!theirs.fooled) return "Your friend didn't fool it. You win.";
  return me > them ? `You beat your friend, ${me} to ${them}.` : me < them ? `Your friend's lie was bigger, ${them} to ${me}.` : `A tie at ${me}.`;
}

/* Starting a round */
const today = () => Math.floor(Date.now() / 864e5);

function tabs() {
  const wins = saved.get("wins", {});
  const make = (text, label, on, go) => {
    const b = document.createElement("button");
    Object.assign(b, {type: "button", textContent: text, onclick: go});
    b.setAttribute("aria-label", label);
    b.setAttribute("aria-pressed", on);
    return b;
  };
  const daily = rules.daily[today() % rules.daily.length];
  $("lie-tabs").replaceChildren(...rules.ladder.map((id, k) => make(wins[id] ? `${k + 1} ✓` : `${k + 1}`,
    `Engine ${k + 1} of ${rules.ladder.length}${wins[id] ? ", fooled" : ""}`, mode.level === k, () => play({level: k}))),
  make(wins[rules.boss] ? "Boss ✓" : "Boss", "The boss: a tougher AI, trained on simulated lies that worked", mode.level === rules.ladder.length, () => play({level: rules.ladder.length})),
  make(wins[daily] ? "Today's ✓" : "Today's", "Today's engine, the same for everyone", !!mode.daily, () => play({daily: true})));
}

async function get(name, how = "json") {
  const reply = await fetch(`game/${name}`);
  if (!reply.ok) throw new Error(`${name}: ${reply.status}`);
  return how === "json" ? reply.json() : reply;
}

let turn = 0;
async function play(how, against = null) {
  const mine = ++turn, held = game.contains(document.activeElement);
  mode = how;
  if (state === "scanning") { state = "asleep"; scan = null; }  // the old round never ends under a new one
  const id = how.engine ?? (how.daily ? rules.daily[today() % rules.daily.length] : [...rules.ladder, rules.boss][how.level]);
  let engine;
  try {
    engine = await get(`e${id}.json`);
    if (id === rules.boss) tougher ??= await get("v2.json");
  } catch { if (mine === turn) trouble(() => play(how, against)); return; }
  if (mine !== turn) return;
  if (against && against.lines.length !== engine.pens) return play({level: 0});  // a broken dare
  round = openRound(rules, model, engine, id === rules.boss ? tougher : null);
  lines = Array.from({length: engine.pens}, () => Array(rules.flights).fill(null));
  dare = against;
  active = scan = verdict = null;
  limit = (8 + 4 * engine.pens) * 1000;
  game.classList.remove("caught", "won", "over");
  $("lie-retry").hidden = !failed;
  $("lie-pitch").textContent = id === rules.boss ? "A tougher AI, trained on simulated lies that beat the last one."
    : "This engine is about to fail. Redraw its gauges so the AI says it’s healthy.";
  $("lie-end").hidden = true;
  $("lie-foot").hidden = false;
  $("lie-foot").classList.remove("off");
  $("lie-send").disabled = true;
  $("lie-sent").textContent = "";
  $("lie-share").textContent = "Dare a friend";
  buildStrips();
  tabs();
  wake();
  if (held && !game.contains(document.activeElement)) strips[0].pad.focus({preventScroll: true});  // its button has gone
}

function wake() {
  if (!model) { if (!failed) say("Shh. It's waking up…"); return; }
  honest = round.judge(asSent());
  if (dare) dare.verdict ??= round.judge(dare.lines);
  $("lie-dare").hidden = !dare;
  $("lie-tabs").hidden = !!dare || !saved.get("played");  // nothing to choose before a first round
  $("lie-untimed").hidden = false;
  $("lie-over").hidden = true;
  if (dare) $("lie-dare").textContent = dare.verdict.fooled ? `A friend made it say ${flightsLeft(dare.verdict.belief)}. Beat that.` : "A friend tried to fool this one and failed. Your turn.";
  state = "ready";
  asked = performance.now();
  react();
}

function trouble(again = load) {
  $("lie-retry").onclick = again;
  say("The AI didn't load.");
  $("lie-retry").hidden = false;
}

/* A dare is the engine and the lie itself, so the friend's page works out the score. */
function readDare() {
  const [, engine, text] = location.hash.match(/^#dare=(\d+)\.([\w.~-]+)$/) ?? [];
  if (!engine) return null;
  const id = +engine;
  if (![...rules.ladder, ...rules.daily, rules.boss].includes(id)) return null;
  const drawn = read(text, text.split("~").length, rules);
  return drawn && {id, lines: drawn};
}

async function share() {
  const url = `${location.origin}${location.pathname}#dare=${round.engine.engine}.${write(lines, rules)}`;
  const text = verdict.fooled ? `I made an AI believe a dying jet engine had ${flightsLeft(verdict.belief)} flights left. Beat my lie.`
    : "I tried to lie to an AI about a dying jet engine and lost. Can you fool it?";
  try {
    if (navigator.share && matchMedia("(pointer:coarse)").matches) await navigator.share({text, url});
    else {
      await navigator.clipboard.writeText(`${text} ${url}`);
      $("lie-share").textContent = "Link copied";
    }
  } catch (error) {
    if (error.name !== "AbortError") prompt("Copy this link", url);
  }
}

let before = 0, away = 0;
document.addEventListener("visibilitychange", () => {  // the clock waits while the tab is hidden
  if (document.hidden) away = performance.now();
  else if (away && state === "drawing") clock += performance.now() - Math.max(away, clock);
});
function tick(now) {
  requestAnimationFrame(tick);
  const dt = Math.min(60, now - before);
  before = now;
  const box = game.getBoundingClientRect();
  if (box.bottom < 0 || document.hidden) return;
  const w = eye.want;
  if (state === "drawing") {
    const spent = untimed ? 0 : now - clock;
    $("lie-seconds").textContent = untimed ? "No clock" : `${Math.ceil(Math.max(0, limit - spent) / 1000)} seconds`;
    $("lie-bar").style.transform = `scaleX(${clamp(1 - spent / limit, 0, 1)})`;
    if (spent > limit) send();
  } else if (state === "ready") {
    $("lie-seconds").textContent = untimed ? "No clock" : `${limit / 1000} seconds`;
    $("lie-bar").style.transform = "";
  }
  if (state === "scanning") stepScan(now);
  const face = $("lie-eye").getBoundingClientRect(), target = active ?? (verdict && state === "drawing" && strips[blamed]);
  if (scan?.at != null || target) {
    const s = target || strips[Math.floor(strips.length / 2)], r = s.box.getBoundingClientRect();
    const [tx, ty] = scan ? [across(s, scan.at), r.height / 2] : s.tip ?? [r.width * .7, r.height / 2];
    const dx = r.left + tx - face.left - face.width / 2, dy = r.top + ty - face.top - face.height / 2, far = Math.hypot(dx, dy) || 1;
    [w.x, w.y] = [dx / far, dy / far];
  } else [w.x, w.y] = [0, 0];
  w.lid = state === "asleep" ? 1 : state === "won" ? .02 : game.classList.contains("caught") ? .5 : .12 + .4 * eye.heat;
  w.tilt = game.classList.contains("caught") ? 1 : 0;
  if (rules && round) strips.forEach(s => paint(s, now));
  drawEye(dt);
  tune();
}

async function load() {
  $("lie-retry").hidden = true;
  failed = false;
  say("Shh. It's waking up…");
  try {
    rules ??= await get("rules.json");
    const from = readDare(), wins = saved.get("wins", {});
    const level = rules.ladder.findIndex(id => !wins[id]);
    const opened = play(from ? {engine: from.id} : {level: level < 0 ? rules.ladder.length : level}, from);
    model ??= readModel(await new Response((await get("model.bin.gz", "raw")).body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
    await opened;
    if (state === "asleep" && round) {
      const drawn = lines;
      round = openRound(rules, model, round.engine, boss() ? tougher : null);
      lines = drawn;
      wake();
    }
  } catch { failed = true; trouble(); }
}

$("lie-send").onclick = send;
$("lie-share").onclick = share;
$("lie-over").onclick = () => play(mode, dare);
$("lie-sound").onclick = () => sound($("lie-sound").getAttribute("aria-pressed") !== "true");
if (saved.get("sound", false)) addEventListener("pointerdown", () => sound(true), {once: true});  // browsers want a tap first
$("lie-untimed").onclick = () => {
  untimed = !untimed;
  $("lie-bar").hidden = untimed;
  $("lie-untimed").textContent = untimed ? "Use the clock" : "No clock, please";
};
addEventListener("resize", measure);
addEventListener("hashchange", () => { const from = rules && readDare(); if (from) play({engine: from.id}, from); });
requestAnimationFrame(tick);
load();
