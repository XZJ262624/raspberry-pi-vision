// End-to-end check with the installed Edge browser; no npm dependencies.
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const {spawn} = require('node:child_process');
const assert = require('node:assert/strict');
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const output = __dirname;
const visualOnly = process.argv.includes('--visual-only');
const screenshotPrefix = visualOnly ? 'color_update' : 'mode_switch';
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'rpi-mode-browser-'));
const browser = spawn('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', [
  '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
  '--remote-debugging-port=0', '--remote-debugging-address=127.0.0.1',
  '--user-data-dir=' + profile, 'about:blank'
], {windowsHide: true, stdio: 'ignore'});
let socket, browserError;
browser.on('error', error => { browserError = error; });
async function until(check, description, timeout = 12000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (browserError) throw browserError;
    const value = await check();
    if (value) return value;
    await wait(150);
  }
  throw Error('Timed out: ' + description);
}
(async () => {
  const activePort = path.join(profile, 'DevToolsActivePort');
  await until(() => fs.existsSync(activePort), 'browser startup');
  const port = fs.readFileSync(activePort, 'utf8').split('\n')[0];
  const targets = await (await fetch('http://127.0.0.1:' + port + '/json/list')).json();
  socket = new WebSocket(targets.find(target => target.type === 'page').webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
  let id = 0;
  const pending = new Map(), errors = [];
  socket.onmessage = event => {
    const message = JSON.parse(event.data);
    if (message.method === 'Runtime.exceptionThrown') errors.push(message.params.exceptionDetails);
    const call = pending.get(message.id);
    if (call) {
      pending.delete(message.id); clearTimeout(call.timer);
      message.error ? call.reject(Error(JSON.stringify(message.error))) : call.resolve(message.result);
    }
  };
  function cdp(method, params = {}) {
    return new Promise((resolve, reject) => {
      const requestId = ++id;
      const timer = setTimeout(() => { pending.delete(requestId); reject(Error('CDP timeout: ' + method)); }, 10000);
      pending.set(requestId, {resolve, reject, timer});
      socket.send(JSON.stringify({id: requestId, method, params}));
    });
  }
  async function evaluate(expression) {
    const response = await cdp('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
    if (response.exceptionDetails) throw Error(JSON.stringify(response.exceptionDetails));
    return response.result.value;
  }
  await cdp('Runtime.enable');
  await cdp('Page.enable');
  await cdp('Emulation.setDeviceMetricsOverride', {width: 1100, height: 1000, deviceScaleFactor: 1, mobile: false});
  await cdp('Page.navigate', {url: process.argv[2] || 'http://127.0.0.1:18081'});
  await until(() => evaluate("document.querySelector('[data-mode=face]')?.disabled === false && document.querySelector('#frame').naturalWidth === 640"), 'live camera and enabled controls');
  const steps = [];
  let previousFrame = -1;
  for (const mode of visualOnly ? [] : ['face', 'expression', 'letters', 'face', 'preview', 'letters']) {
    await evaluate(`document.querySelector('[data-mode="${mode}"]').click()`);
    const result = await until(async () => {
      const snapshot = await evaluate(`({state:JSON.parse(document.querySelector('#status').textContent),active:document.querySelector('[aria-pressed="true"]')?.dataset.mode,error:document.querySelector('#error').textContent})`);
      if (snapshot.error) throw Error(snapshot.error);
      return snapshot.state.mode === mode && snapshot.active === mode && snapshot.state.frame > previousFrame ? snapshot : false;
    }, 'UI switch to ' + mode);
    previousFrame = result.state.frame;
    steps.push({mode, frame: previousFrame});
  }
  await wait(500);
  const desktop = await cdp('Page.captureScreenshot', {format: 'png', captureBeyondViewport: true});
  fs.writeFileSync(path.join(output, screenshotPrefix + '_desktop.png'), Buffer.from(desktop.data, 'base64'));
  await cdp('Emulation.setDeviceMetricsOverride', {width: 390, height: 844, deviceScaleFactor: 1, mobile: true});
  await wait(300);
  assert.equal(await evaluate('document.documentElement.scrollWidth <= window.innerWidth'), true, 'mobile horizontal overflow');
  const mobile = await cdp('Page.captureScreenshot', {format: 'png', captureBeyondViewport: true});
  fs.writeFileSync(path.join(output, screenshotPrefix + '_mobile.png'), Buffer.from(mobile.data, 'base64'));
  assert.equal(errors.length, 0, JSON.stringify(errors));
  const appearance = await evaluate(`({background:getComputedStyle(document.body).backgroundColor,buttons:document.querySelectorAll('[data-mode]').length,removedBlocks:document.querySelectorAll('h1,#hint,#result').length,currentMode:JSON.parse(document.querySelector('#status').textContent).mode})`);
  const report = {checked_at: new Date().toISOString(), steps, appearance, javascript_errors: errors, mobile_no_overflow: true};
  fs.writeFileSync(path.join(output, visualOnly ? 'color_update_browser_check.json' : 'mode_browser_check.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  await cdp('Browser.close');
})().catch(error => { console.error(error); process.exitCode = 1; }).finally(() => {
  if (socket) socket.close();
  if (browser.exitCode === null) browser.kill();
});
