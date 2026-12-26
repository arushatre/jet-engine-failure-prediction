// Write site/share.png (1200x630), site/apple-touch-icon.png and docs/demo.gif from the real page.
// Run: node scripts/share_image.mjs   (needs node 22+, ffmpeg and Google Chrome; set CHROME to override)
// Add the public URL to film the GIF with live predictions: node scripts/share_image.mjs https://...
// The page runs its default freeze sabotage with no API behind it, so it replays the recorded
// real reply (tests/test_demo.py pins that it equals the model's answer).
import {execFileSync, spawn} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync} from 'node:fs';
import {createServer} from 'node:http';
import {tmpdir} from 'node:os';
import {extname, join, normalize} from 'node:path';

const site = new URL('../site/', import.meta.url).pathname;
const types = {'.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.svg': 'image/svg+xml'};
const server = createServer((request, response) => {
  const path = normalize(new URL(request.url, 'http://x').pathname);
  try {
    const file = readFileSync(join(site, path === '/' ? 'index.html' : path));
    response.writeHead(200, {'Content-Type': types[extname(path) || '.html']}).end(file);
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
  socket.onmessage = m => { const d = JSON.parse(m.data); pending[d.id]?.(d); };
  const send = (method, params = {}) => new Promise((done, fail) => {
    pending[++id] = d => d.error ? fail(new Error(d.error.message)) : done(d.result);
    socket.send(JSON.stringify({id, method, params}));
  });
  const run = async expression => (await send('Runtime.evaluate', {expression, returnByValue: true})).result.value;
  const size = (width, height, deviceScaleFactor) =>
    send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor, mobile: false});
  const save = async name => {
    writeFileSync(join(site, name), Buffer.from((await send('Page.captureScreenshot')).data, 'base64'));
    console.log(name, statSync(join(site, name)).size, 'bytes');
  };
  await send('Page.enable');
  await send('Emulation.setEmulatedMedia', {features: [
    {name: 'prefers-color-scheme', value: 'light'}, {name: 'prefers-reduced-motion', value: 'reduce'}]});
  await size(800, 420, 1.5); // 1200x630 pixels, with type that stays readable in a small preview
  await send('Page.navigate', {url: `http://127.0.0.1:${server.address().port}/`});
  await until('the demo to finish', () => run("!!document.getElementById('d-end')?.textContent"));
  await run(`(() => {
    const $ = id => document.getElementById(id), box = document.createElement('div');
    const pitch = document.querySelector('h1').textContent;
    box.id = 'share';
    box.innerHTML = '<b></b><h1></h1><div class="box"></div>';
    box.querySelector('b').textContent = 'Failcast';
    box.querySelector('h1').textContent = pitch;
    box.querySelector('.box').append($('d-now'), $('d-chart'));
    document.body.replaceChildren(box);
    const style = document.createElement('style');
    style.textContent = 'html{overflow:hidden}#share{padding:20px 32px}#share>b{font-size:15px}'
      + '#share h1{font-size:28px;max-width:none;margin-top:4px}#share .box{margin-top:14px;padding:10px 20px 14px}'
      + '#share #d-now{margin:0;border-top:0}#share #d-chart{height:190px;margin-top:6px}';
    document.head.append(style);
  })()`);
  await wait(500); // the chart redraws to its new size
  await save('share.png');

  await size(180, 180, 1);
  await send('Page.navigate', {url: 'about:blank'});
  // iOS rounds the corners itself and turns transparent ones black, so the tile is square here.
  const mark = readFileSync(join(site, 'favicon.svg'), 'utf8').replace(" rx='4'", '').replace('<svg ', "<svg width='180' height='180' ");
  await run(`document.body.style.margin = 0; document.body.innerHTML = ${JSON.stringify(mark)}`);
  await wait(300);
  await save('apple-touch-icon.png');

  // The guided run, as a visitor sees it, at 5 frames a second.
  await send('Emulation.setEmulatedMedia', {features: [
    {name: 'prefers-color-scheme', value: 'light'}, {name: 'prefers-reduced-motion', value: 'no-preference'}]});
  await size(1000, 640, 1); // wide enough for the controls to sit beside the chart
  await send('Page.navigate', {url: process.argv[2] ?? `http://127.0.0.1:${server.address().port}/`});
  await until('the demo data', () => run("!document.getElementById('d-go').disabled"));
  await run("document.getElementById('d-chart').scrollIntoView()"); // it plays once it is on screen
  await until('the first replay', () => run("!!document.getElementById('d-end')?.textContent"));
  await run("document.documentElement.style.scrollbarWidth = 'none'; document.querySelector('header.top').remove(); document.getElementById('d-go').click()");
  await wait(300);
  await run("scrollTo(0, document.getElementById('demo-box').getBoundingClientRect().top + scrollY - 16)");
  const frames = join(profile, 'frames'), gif = new URL('../docs/demo.gif', import.meta.url).pathname;
  mkdirSync(frames);
  for (let n = 0, start = Date.now(); n < 110; n++) {
    await wait(Math.max(0, start + n * 200 - Date.now()));
    writeFileSync(join(frames, `${String(n).padStart(3, '0')}.png`),
      Buffer.from((await send('Page.captureScreenshot')).data, 'base64'));
  }
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', '5', '-i', join(frames, '%03d.png'),
    '-vf', 'split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none', gif]);
  console.log('demo.gif', statSync(gif).size, 'bytes');
  socket.close();
} finally {
  chrome.kill();
  server.close();
  await wait(500);
  rmSync(profile, {recursive: true, force: true, maxRetries: 5});
}
