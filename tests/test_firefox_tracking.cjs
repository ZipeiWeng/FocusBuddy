const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const filename = path.join(__dirname, '../data_collection/PC/browser/extension_firefox/background.js');
const source = fs.readFileSync(filename, 'utf8');
const manifest = JSON.parse(fs.readFileSync(path.join(path.dirname(filename), 'manifest.json'), 'utf8'));

function load(options = {}) {
  const state = {enabled: false, autoText: false, browserLabel: 'auto', extraBlocked: '',
    runtimeName: 'Firefox', alarmExists: true, ...options};
  const listeners = {};
  const requests = [];
  const warnings = [];
  const timers = new Map();
  const warm = [];
  let timerId = 0;
  let alarmsCreated = 0;
  const event = key => ({addListener: callback => {listeners[key] = callback;}});
  const tab = {id: 4, active: true, incognito: false, windowId: 1,
    url: 'https://example.com/article?private=value', title: 'Synthetic public page'};
  const api = {
    storage: {local: {get: async () => ({enabled: state.enabled, autoText: state.autoText,
      browserLabel: state.browserLabel, extraBlocked: state.extraBlocked})}, onChanged: event('storage')},
    runtime: {id: 'focusbuddy-iot@local.test', getManifest: () => manifest,
      getBrowserInfo: async () => ({name: state.runtimeName}), onInstalled: event('installed'),
      onStartup: event('startup'), onMessage: event('message')},
    tabs: {query: async () => [tab], get: async () => tab,
      onActivated: event('activated'), onUpdated: event('updated')},
    windows: {get: async () => ({focused: true}), WINDOW_ID_NONE: -1, onFocusChanged: event('focus')},
    alarms: {get: async () => state.alarmExists ? {name: 'focusbuddy_browser_heartbeat'} : undefined,
      create: async () => {alarmsCreated++; state.alarmExists = true;}, onAlarm: event('alarm')},
    permissions: {contains: async () => false},
    scripting: {executeScript: async () => {
      if (state.pauseDuringProbe) state.enabled = false;
      return [{frameId: 0, result: {focused: true}}];
    }},
  };
  const context = vm.createContext({browser: api, URL, AbortController,
    navigator: {userAgent: 'Firefox/140.0'}, console: {warn: (...items) => warnings.push(items)},
    setTimeout: (callback, delay) => {
      if (delay === 0) {warm.push(callback); return ++timerId;}
      assert.equal(delay, 3000);
      timers.set(++timerId, callback);
      return timerId;
    },
    clearTimeout: id => timers.delete(id),
    fetch: async (url, details) => {
      const payload = JSON.parse(details.body);
      requests.push({url, payload, details});
      if (url.endsWith('/tracking-status')) {
        if (state.leaseOffline) throw Error('Receiver unavailable');
        if (state.leaseHangs || state.holdFirstLease && requests.filter(item => item.url.endsWith('/tracking-status')).length === 1) {
          return new Promise((resolve, reject) => {
            state.releaseLease = () => resolve({ok: true, status: 200});
            details.signal.addEventListener('abort', () => reject(Error('Timed out')));
          });
        }
        return {ok: state.leaseStatus !== 500, status: state.leaseStatus || 200};
      }
      assert(url.endsWith('/event'));
      return {ok: true, status: 200, json: async () => ({ok: true, saved: true})};
    },
  });
  vm.runInContext(source, context, {filename});
  return {state, context, requests, listeners, timers, warm, warnings,
    created: () => alarmsCreated,
    leases: () => requests.filter(item => item.url.endsWith('/tracking-status')),
    events: () => requests.filter(item => item.url.endsWith('/event'))};
}

async function settle() {
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));
}

(async () => {
  assert.equal(manifest.version, '3.2.1');
  const paused = load();
  await settle();
  assert.equal(paused.leases().length, 1);
  assert.deepEqual(paused.leases()[0].payload, {
    source: 'browser_extension', browser: 'firefox', enabled: false,
    extra_blocked: '', client_version: manifest.version
  });
  for (const callback of paused.warm.splice(0)) callback();
  await settle();
  assert.equal(paused.events().length, 0, 'Warm-up must not enable paused tracking');
  assert.equal(paused.created(), 0, 'Existing heartbeat schedule must be retained');

  const enabled = load({enabled: true, extraBlocked: 'chatgpt.com private.example', alarmExists: false});
  await settle();
  assert.equal(enabled.created(), 1);
  assert.equal(enabled.leases()[0].payload.enabled, true);
  assert.equal(enabled.leases()[0].payload.extra_blocked, 'chatgpt.com private.example');
  assert.equal(enabled.events().length, 0, 'Warm capture must wait for the initial lease');
  for (const callback of enabled.warm.splice(0)) callback();
  await settle();
  assert.equal(enabled.events().length, 1);
  assert.equal(enabled.events()[0].payload.client_version, manifest.version);
  assert.equal(enabled.requests[0].url, 'http://127.0.0.1:8766/tracking-status');
  assert.equal(enabled.leases()[0].details.headers['X-FocusBuddy-Source'], 'browser-extension-v1');
  assert.equal(enabled.leases()[0].details.headers['Content-Type'], 'application/json');
  assert.equal(enabled.leases()[0].details.signal.aborted, false);
  assert.equal(enabled.timers.size, 0, 'Successful leases clear their timeout');

  const before = enabled.requests.length;
  await enabled.listeners.alarm({name: 'focusbuddy_browser_heartbeat'});
  assert.equal(enabled.requests[before].url, 'http://127.0.0.1:8766/tracking-status');
  assert.equal(enabled.requests[before + 1].url, 'http://127.0.0.1:8766/event');
  await enabled.listeners.installed();
  await enabled.listeners.startup();
  assert.equal(enabled.created(), 1, 'Lifecycle refresh must not reset an existing alarm');

  for (const key of ['enabled', 'extraBlocked', 'autoText', 'browserLabel']) {
    const oldCount = enabled.leases().length;
    enabled.listeners.storage({[key]: {newValue: true}}, 'local');
    await settle();
    assert.equal(enabled.leases().length, oldCount + 1, `Refresh tracking lease for ${key}`);
  }
  const oldCount = enabled.leases().length;
  enabled.listeners.storage({enabled: {newValue: true}}, 'sync');
  enabled.listeners.storage({unrelated: {newValue: true}}, 'local');
  await settle();
  assert.equal(enabled.leases().length, oldCount);

  enabled.state.enabled = false;
  enabled.listeners.storage({enabled: {newValue: false}}, 'local');
  await settle();
  assert.equal(enabled.leases().at(-1).payload.enabled, false, 'Pausing immediately revokes the receiver lease');
  const eventCount = enabled.events().length;
  await enabled.listeners.alarm({name: 'focusbuddy_browser_heartbeat'});
  assert.equal(enabled.events().length, eventCount, 'Disabled heartbeat sends only false status, never page events');
  const result = await enabled.listeners.message({type: 'captureNow'});
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'paused');

  const racedPause = load({enabled: true, pauseDuringProbe: true});
  await settle();
  const racedResult = await racedPause.context.captureTab(4, 'manual');
  assert.equal(racedResult.reason, 'paused');
  assert.equal(racedPause.events().length, 0, 'Pause during probing prevents a stale enabled event');

  const ordered = load({enabled: true, holdFirstLease: true});
  await settle();
  assert.equal(ordered.leases().length, 1);
  ordered.state.enabled = false;
  ordered.listeners.storage({enabled: {newValue: false}}, 'local');
  await settle();
  assert.equal(ordered.leases().length, 1, 'Only one lease request may be in flight');
  ordered.state.releaseLease();
  await settle();
  assert.deepEqual(ordered.leases().map(item => item.payload.enabled), [true, false]);

  const notFirefox = load({enabled: true, runtimeName: 'Chromium', browserLabel: 'firefox'});
  await settle();
  await notFirefox.context.syncTrackingStatus();
  assert.equal(notFirefox.leases().length, 0, 'A manual Firefox label cannot activate native Firefox monitoring');

  for (const options of [{leaseOffline: true}, {leaseStatus: 500}]) {
    const offline = load({enabled: true, ...options});
    await settle();
    assert.equal(await offline.context.syncTrackingStatus(), false);
    assert(offline.warnings.length > 0, 'Failed lease delivery is diagnostic, not an uncaught rejection');
    assert(offline.warnings.every(items => !JSON.stringify(items).includes('Synthetic public page')));
  }
  const timeout = load({leaseHangs: true});
  await settle();
  assert.equal(timeout.timers.size, 1);
  for (const callback of [...timeout.timers.values()]) callback();
  await settle();
  assert.equal(timeout.leases()[0].details.signal.aborted, true);
  assert.equal(timeout.timers.size, 0);

  for (const test of [paused, enabled, ordered]) {
    for (const {payload} of test.leases()) {
      assert.deepEqual(Object.keys(payload).sort(), ['browser', 'client_version', 'enabled', 'extra_blocked', 'source']);
      assert.equal(payload.browser, 'firefox');
      assert.equal(typeof payload.enabled, 'boolean');
      assert(!JSON.stringify(payload).includes('Synthetic public page'));
      assert(!JSON.stringify(payload).includes('example.com/article'));
    }
  }
  console.log('PASS: Firefox opt-in leases, ordered pause/re-enable, lifecycle/heartbeat refresh, unchanged alarm, runtime identity, content-free payloads, timeout/offline handling, warm-up and manual diagnostics.');
})().catch(error => {console.error(error); process.exitCode = 1;});
