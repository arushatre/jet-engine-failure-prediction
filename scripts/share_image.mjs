// Write site/share.png (1200x630), site/apple-touch-icon.png and docs/game.gif from the real page.
// Run: node scripts/share_image.mjs   (needs node 22+, ffmpeg and Google Chrome; set CHROME to override)
// The GIF is a losing round, then a winning one, drawn with real touches and judged by the real model.
// Give a folder to also get the two rounds as videos: node scripts/share_image.mjs folder
import {execFileSync, spawn} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync} from 'node:fs';
import {createServer} from 'node:http';
import {tmpdir} from 'node:os';
import {extname, join, normalize} from 'node:path';

const site = new URL('../site/', import.meta.url).pathname;
const types = {'.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.svg': 'image/svg+xml', '.css': 'text/css'};
const server = createServer((request, response) => {
  const path = normalize(new URL(request.url, 'http://x').pathname);
  try {
    const file = readFileSync(join(site, path === '/' ? 'index.html' : path));
    response.writeHead(200, {'Content-Type': types[extname(path) || '.html'] ?? 'application/octet-stream'}).end(file);
  } catch { response.writeHead(404).end(); }
}).listen(0, '127.0.0.1');
const profile = mkdtempSync(join(tmpdir(), 'failcast-share-'));
const chrome = spawn(process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'], {stdio: 'ignore'});
const wait = ms => new Promise(r => setTimeout(r, ms));
async function until(what, attempt) {
  for (let i = 0; i < 100; i++, await wait(200)) {
    try { const value = await attempt(); if (value) return value; } catch {}
  }
  throw new Error(`timed out waiting for ${what}`);
}

try {
  const port = await until('Chrome', () => readFileSync(join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0]);
  const page = await until('a tab', async () =>
    (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page'));
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise(r => socket.onopen = r);
  let id = 0;
  const pending = {};
  const film = [];
  socket.onmessage = m => {
    const d = JSON.parse(m.data);
    pending[d.id]?.(d);
    if (d.method !== 'Page.screencastFrame') return;
    film.push({at: d.params.metadata.timestamp, data: d.params.data});
    send('Page.screencastFrameAck', {sessionId: d.params.sessionId});
  };
  const send = (method, params = {}) => new Promise((done, fail) => {
    pending[++id] = d => d.error ? fail(new Error(d.error.message)) : done(d.result);
    socket.send(JSON.stringify({id, method, params}));
  });
  const run = async expression => (await send('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true})).result.value;
  const size = (width, height, deviceScaleFactor) =>
    send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor, mobile: false});
  const save = async name => {
    writeFileSync(join(site, name), Buffer.from((await send('Page.captureScreenshot')).data, 'base64'));
    console.log(name, statSync(join(site, name)).size, 'bytes');
  };
  await send('Page.enable');
  await send('Emulation.setEmulatedMedia', {features: [
    {name: 'prefers-color-scheme', value: 'light'}, {name: 'prefers-reduced-motion', value: 'no-preference'}]});
  // The game on a phone. joins is where each gauge was before the part a player redraws.
  const home = `http://127.0.0.1:${server.address().port}/`;
  const phone = () => send('Emulation.setDeviceMetricsOverride', {width: 390, height: 664, deviceScaleFactor: 2, mobile: true});
  const ready = () => until('the game', () => run("/^(This one|I)/.test(document.getElementById('lie-voice').textContent)"));
  const plan = () => run(`(async () => {
    const [{openRound}, rules] = await Promise.all([import('/game/judge.js'), fetch('/game/rules.json').then(r => r.json())]);
    const engine = await fetch('/game/e' + rules.ladder[0] + '.json').then(r => r.json()), {trend} = openRound(rules, null, engine);
    return [...document.querySelectorAll('.lie-pad')].map((pad, p) => {
      const b = pad.getBoundingClientRect(), old = trend[p].slice(-50, -45).reduce((a, v) => a + v / 5, 0);
      return {x: b.x, y: b.y, w: b.width, h: b.height, joins: old, falls: pad.parentNode.classList.contains('falls')};
    });
  })()`);
  async function draw(pad, from, to, steps = 32) {
    for (let k = 0; k <= steps; k++, await wait(18)) {
      const t = k / steps, up = (pad.joins + from + (to - from) * t + Math.sin(t * 8) * .012 + .3) / 1.6;
      await send('Input.dispatchTouchEvent', {type: k ? 'touchMove' : 'touchStart',
        touchPoints: [{x: pad.x + 1 + t * (pad.w - 3), y: pad.y + pad.h * (pad.falls ? up : 1 - up)}]});
    }
    await send('Input.dispatchTouchEvent', {type: 'touchEnd', touchPoints: []});
  }
  async function round(lies) {
    await wait(900); // for the page to stop scrolling
    const pads = await plan();
    for (const [k, pad] of pads.entries()) { await draw(pad, ...lies[k]); await wait(250); }
    await run("document.getElementById('lie-send').click()");
    await until('the reveal', () => run("!document.getElementById('lie-end').hidden"));
  }
  await send('Emulation.setTouchEmulationEnabled', {enabled: true});
  await phone();
  await send('Page.navigate', {url: home});
  await ready();
  await send('Page.startScreencast', {format: 'png', maxWidth: 390, maxHeight: 664});
  await round([[-.1, -.35], [0, .1]]); // far too good to be true
  if (!await run("document.getElementById('game').classList.contains('caught')")) throw new Error('the losing round was not caught');
  await wait(3000);
  const cut = film.length;
  await run("document.getElementById('lie-next').click()");
  await ready();
  await round([[0, .1], [0, .1]]);
  if (!await run("document.getElementById('game').classList.contains('won')")) throw new Error('not won: ' + await run("document.getElementById('lie-why').textContent + document.getElementById('lie-seconds').textContent"));
  await wait(3500);
  await send('Page.stopScreencast');
  const reel = (name, shots, ...options) => {
    const folder = join(profile, name);
    mkdirSync(folder);
    const list = shots.map(({at, data}, n) => {
      writeFileSync(join(folder, `${n}.png`), Buffer.from(data, 'base64'));
      return `file '${join(folder, `${n}.png`)}'\nduration ${Math.max(.01, (shots[n + 1]?.at ?? at + 2) - at).toFixed(3)}`;
    });
    writeFileSync(join(folder, 'list.txt'), list.join('\n'));
    execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', join(folder, 'list.txt'), ...options]);
  };
  const gif = new URL('../docs/game.gif', import.meta.url).pathname;
  reel('gif', film, '-vf', 'fps=10,scale=312:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=48[p];[b][p]paletteuse=dither=none', gif);
  console.log('game.gif', statSync(gif).size, 'bytes');
  if (process.argv[2]) for (const [name, shots] of [['losing', film.slice(0, cut)], ['winning', film.slice(cut)]])
    reel(name, shots, '-vf', 'fps=30,scale=390:664', '-pix_fmt', 'yuv420p', join(process.argv[2], `${name}.mp4`));

  // The share image: the eye itself, on the sky of a lie that is nearly caught.
  await send('Emulation.setTouchEmulationEnabled', {enabled: false});
  await size(800, 420, 1.5); // 1200x630 pixels, with type that stays readable in a small preview
  await send('Page.navigate', {url: `${home}?share`});
  await ready();
  await run(`(() => {
    const game = document.getElementById('game'), eye = document.getElementById('lie-eye').cloneNode(true), box = document.createElement('div');
    eye.querySelector('#lie-top').setAttribute('d', 'M-100-110H100V-34Q0 -14 -100 -34Z');
    eye.querySelector('#lie-low').setAttribute('d', 'M-100 110H100V52Q0 74 -100 52Z');
    eye.querySelector('#lie-pupil').setAttribute('transform', 'translate(-24 6) scale(.92)');
    box.id = 'share';
    box.innerHTML = '<div><h1>Can you fool it?</h1><p>This jet engine is about to fail. Make the AI say it’s healthy.</p><b>Failcast</b></div>';
    box.append(eye);
    document.body.replaceChildren(box);
    const style = document.createElement('style');
    style.textContent = 'html{overflow:hidden}#share{height:420px;background:#ffb45f;color:#10222f;display:grid;grid-template-columns:1fr 330px;gap:24px;align-items:center;padding:0 40px}'
      + '#share h1{font-size:76px;line-height:.95;font-weight:800;letter-spacing:-.045em;max-width:none}#share p{margin:18px 0 26px;font-size:23px;line-height:1.35;font-weight:500;max-width:22em}#share b{font-size:17px}#share svg{grid-area:auto;margin:0;width:330px;overflow:visible}';
    document.head.append(style);
  })()`);
  await wait(300);
  await save('share.png');

  await size(180, 180, 1);
  await send('Page.navigate', {url: 'about:blank'});
  // iOS rounds the corners itself and turns transparent ones black, so the tile is square here.
  const mark = readFileSync(join(site, 'favicon.svg'), 'utf8').replace(" rx='4'", '').replace('<svg ', "<svg width='180' height='180' ");
  await run(`document.body.style.margin = 0; document.body.innerHTML = ${JSON.stringify(mark)}`);
  await wait(300);
  await save('apple-touch-icon.png');

  socket.close();
} finally {
  chrome.kill();
  server.close();
  await wait(500);
  rmSync(profile, {recursive: true, force: true, maxRetries: 5});
}
