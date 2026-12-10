const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const browserRoot = path.join(__dirname, '../data_collection/PC/browser');
const versionFor = variant => variant === 'extension' ? '3.2.2' : '3.2.1';

function load(variant, options = {}) {
  const state = {enabled: false, autoText: false, focused: true, alarmExists: true,
    version: versionFor(variant), httpStatus: 200, receipt: {ok: true, saved: true}, ...options};
  const tab = {id: 11, windowId: 1, active: true, incognito: false,
    url: options.url || 'https://chatgpt.com/c/private-id?secret=private#private', title: 'Synthetic conversation title'};
  const calls = {fetch: [], scripts: [], alarmGet: 0, alarmCreate: 0, query: 0};
  const listeners = {};
  const fastTimers = new Map();
  class Clock extends Date {
    static now() {return state.clock ?? Date.now();}
    constructor(...args) {super(...(args.length ? args : [Clock.now()]));}
  }
  const event = name => ({addListener: callback => {listeners[name] = callback;}});
  const api = {
    runtime: {id: 'focusbuddy-test', getManifest: () => ({version: state.version}),
      getURL: file => 'chrome-extension://focusbuddy-test/' + file,
      onInstalled: event('installed'), onStartup: event('startup'), onMessage: event('message')},
    storage: {onChanged: event('storage'), local: {get: async () => ({enabled: state.enabled, autoText: state.autoText,
      browserLabel: 'chrome', extraBlocked: state.extraBlocked || ''})}},
    tabs: {get: async () => {if (state.closed) throw Error('Tab closed'); return {...tab};},
      query: async () => {calls.query++; return state.noTabs ? [] : [{...tab}];},
      onActivated: event('activated'), onUpdated: event('updated')},
    windows: {get: async () => ({focused: state.focused}), WINDOW_ID_NONE: -1, onFocusChanged: event('focused')},
    permissions: {contains: async () => true},
    scripting: {executeScript: async details => {
      calls.scripts.push(details);
      if (state.afterScript) state.afterScript(state, tab);
      return [{result: {page_h1: 'Synthetic heading', meta_description: 'Synthetic description', visible_text_excerpt: 'Synthetic body'}}];
    }},
    alarms: {get: async () => {calls.alarmGet++; return state.alarmExists ? {name: 'focusbuddy_browser_heartbeat'} : undefined;},
      create: async () => {calls.alarmCreate++; state.alarmExists = true;}, onAlarm: event('alarm')},
  };
  const context = vm.createContext({URL, AbortController, Date:Clock,
    navigator: {userAgent: 'Chrome/140.0.0.0'},
    [variant === 'extension' ? 'chrome' : 'browser']: api,
    console: {warn() {}},
    setTimeout: (callback, delay) => {
      if (delay === 4800 || delay === 250) {
        const id = Symbol('fast heartbeat');
        fastTimers.set(id, {callback, delay});
        return id;
      }
      assert.equal(delay, 5000);
      return setTimeout(callback, 10);
    },
    clearTimeout: id => {if (typeof id === 'symbol') fastTimers.delete(id); else clearTimeout(id);},
    fetch: async (endpoint, details) => {
      calls.fetch.push({endpoint, details, payload: JSON.parse(details.body)});
      if (state.hangs) return new Promise((resolve, reject) => {
        details.signal.addEventListener('abort', () => reject(Object.assign(Error('Timeout'), {name: 'AbortError'})));
      });
      if (state.networkError) throw Error('Synthetic connection failure');
      return {ok: state.httpStatus === 200, status: state.httpStatus, json: async () => {
        if (state.badJSON) throw Error('Malformed receipt');
        return state.receipt;
      }};
    },
  });
  const filename = path.join(browserRoot, variant, 'background.js');
  vm.runInContext(fs.readFileSync(filename, 'utf8'), context, {filename});
  async function nextHeartbeat(expectedDelay = 4800) {
    assert.equal(fastTimers.size, 1, 'Exactly one fast heartbeat is scheduled');
    const [[id, {callback, delay}]] = fastTimers;
    assert.equal(delay, expectedDelay);
    fastTimers.delete(id);
    state.clock = Clock.now() + delay;
    callback();
    if (delay === 250) return new Promise(resolve => setImmediate(resolve));
    return vm.runInContext('heartbeatInFlight', context);
  }
  return {context, state, tab, calls, listeners, api, fastTimers, nextHeartbeat, ready: vm.runInContext('workerReady', context)};
}

async function fastChromeHeartbeat() {
  const worker = load('extension', {enabled:true, autoText:true, clock:1700000000000, url:'https://example.com/work?a=private'});
  await worker.ready;
  // Startup + two passive ticks on an unchanged tab all produce fresh metadata.
  await worker.nextHeartbeat();
  await worker.nextHeartbeat();
  assert.equal(worker.calls.fetch.length, 3);
  for (const {payload} of worker.calls.fetch) {
    assert.equal(payload.event_type, 'heartbeat');
    assert.equal(payload.content_allowed, false);
    assert.equal(payload.url, 'https://example.com/work');
    assert.equal(payload.visible_text_excerpt, '');
  }
  assert.equal(worker.calls.scripts.length, 0, 'Fast refresh must not use the granted body-text permission');

  // A recovery alarm and a timer from the same instant share one pending request.
  worker.state.clock += 4800;
  const first = worker.context.refreshHeartbeat();
  worker.listeners.alarm({name:'focusbuddy_browser_heartbeat'});
  assert.equal(worker.context.refreshHeartbeat(), first);
  await first;
  assert.equal(worker.calls.fetch.length, 4);
  assert.equal((await worker.context.refreshHeartbeat()).reason, 'duplicate');
  assert.equal(worker.calls.fetch.length, 4);

  // Revocation is rechecked even when capture is awaiting an API; a previously
  // scheduled timer cannot start a fetch after focus or consent is lost.
  worker.state.focused = false;
  worker.listeners.focused(-1);
  assert.equal(worker.fastTimers.size, 0);
  assert.equal((await worker.context.refreshHeartbeat()).reason, 'background');
  assert.equal(worker.fastTimers.size, 0);
  worker.state.focused = true;
  worker.listeners.focused(1);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(worker.fastTimers.size, 1);
  const beforePause = worker.calls.fetch.length;
  worker.state.enabled = false;
  worker.listeners.storage({enabled:{oldValue:true,newValue:false}},'local');
  assert.equal(worker.fastTimers.size, 0);
  assert.equal((await worker.context.refreshHeartbeat()).reason, 'paused');
  assert.equal(worker.calls.fetch.length, beforePause);
  worker.state.enabled = true;
  worker.state.extraBlocked = 'example.com';
  worker.listeners.storage({enabled:{oldValue:false,newValue:true}},'local');
  assert.equal((await worker.nextHeartbeat()).reason, 'blocked');
  assert.equal(worker.fastTimers.size, 0);
  assert.equal(worker.calls.fetch.length, beforePause);
}

async function recoverChromeHeartbeat() {
  const worker = load('extension', {enabled:true, clock:1700000000000, url:'https://example.com/work'});
  await worker.ready;
  worker.state.noTabs = true;
  assert.equal((await worker.nextHeartbeat()).reason, 'no_tab');
  worker.state.noTabs = false;
  assert.equal((await worker.nextHeartbeat()).reason, 'recorded');
  assert.equal(worker.calls.fetch.length, 2, 'Recover in under 12 s after a transient tab lookup failure');

  worker.state.noTabs = true;
  await worker.nextHeartbeat();
  await worker.nextHeartbeat();
  assert.equal(worker.fastTimers.size, 0, 'Do not poll forever when no tab exists');

  worker.state.noTabs = false;
  worker.state.extraBlocked = 'example.com';
  worker.listeners.storage({extraBlocked:{newValue:worker.state.extraBlocked}}, 'local');
  assert.equal((await worker.nextHeartbeat()).reason, 'blocked');
  assert.equal(worker.calls.fetch.length, 2);
  assert.equal(worker.fastTimers.size, 0);
  worker.state.extraBlocked = '';
  worker.listeners.storage({extraBlocked:{newValue:''}}, 'local');
  assert.equal((await worker.nextHeartbeat()).reason, 'recorded');

  worker.state.enabled = false;
  worker.listeners.storage({enabled:{newValue:false}, extraBlocked:{newValue:''}}, 'local');
  assert.equal(worker.fastTimers.size, 0, 'Pausing always wins over settings changes');
}

async function chromeForegroundChanges() {
  const w = load('extension', {enabled:true, clock:1700000000000, url:'https://example.org/one'});
  await w.ready;
  const flush = () => new Promise(resolve => setImmediate(resolve));
  async function activate(id, path) {
    w.state.clock += 250;
    Object.assign(w.tab, {id, url:'https://example.org/' + path, title:'Shared title'});
    w.listeners.activated({tabId:id});
    await flush();
  }
  await activate(11, 'one');
  await activate(12, 'two');
  await activate(11, 'one');
  assert.deepEqual(w.calls.fetch.slice(1).map(c => [c.payload.event_type, c.payload.path]),
    [['activated', '/one'], ['activated', '/two'], ['activated', '/one']],
    'A rapid return to an earlier tab is a new foreground event, even if both pages have the same title');
  assert.equal((await w.context.captureTab(11, 'updated')).reason, 'duplicate');
  w.listeners.focused(-1);
  w.state.focused = false;
  w.listeners.focused(1); // Win32 focus state may settle after this notification.
  await flush();
  assert.equal(w.calls.fetch.length, 4, 'Do not sample a background tab');
  w.state.focused = true;
  await w.nextHeartbeat(250);
  assert.equal(w.calls.fetch.length, 5, 'Recover foreground evidence without waiting for the minute alarm');
  w.listeners.focused(-1);
  w.listeners.focused(1);
  await flush();
  assert.equal(w.calls.fetch.at(-1).payload.event_type, 'window_focused');
  w.state.autoText = true;
  w.state.afterScript = (_, tab) => {tab.title = 'A new page on the same domain';};
  const before = w.calls.fetch.length;
  await w.context.captureCurrent('updated');
  assert.equal(w.calls.fetch.length, before, 'Never pair a previous title with text from a different page');
  w.state.afterScript = undefined;
  assert.equal((await w.context.captureCurrent('updated')).reason, 'recorded');
  assert.equal(w.calls.fetch.at(-1).payload.page_title, w.tab.title);

  w.listeners.focused(-1);
  w.state.focused = false;
  w.listeners.focused(1);
  await flush();
  await w.nextHeartbeat(250);
  assert.equal(w.fastTimers.size, 0, 'A window that never gains focus is not polled continuously');
  w.listeners.focused(1);
  await flush();
  w.listeners.focused(-1);
  assert.equal(w.fastTimers.size, 0, 'Losing focus must cancel delayed checks');
}

async function privateChromePages() {
  const w = load('extension');
  await w.ready;
  Object.assign(w.state, {enabled:true, autoText:true});
  for (const url of ['https://mail.google.com./', 'https://sub.copilot.microsoft.com/',
                     'https://mail.example.com/', 'https://example.org/l%6Fgin',
                     'https://portal.internal/notes', 'http://127.0.0.1/session',
                     'https://example.org/account/settings', 'https://example.org/bill%69ng']) {
    w.tab.url = url;
    await w.context.captureCurrent('manual');
    assert.equal(w.calls.scripts.length, 0, 'A restricted page must never receive a text reader');
  }
  for (const host of ['chat.mistral.ai', 'copilot.microsoft.com']) {
    w.tab.url = 'https://' + host + '/conversation/secret-id';
    await w.context.captureCurrent('manual');
    assert.equal(w.calls.fetch.at(-1).payload.url, 'https://' + host + '/');
    assert.equal(w.calls.scripts.length, 0);
  }
  assert(w.calls.fetch.every(({payload}) => payload.content_allowed === false));
}

async function popupTest(variant, namespaceMode) {
  const elements = new Map();
  for (const id of ['message','version','status','browserLabel','blocked','receiver','capture','auto','metadata','pause','revoke']) {
    elements.set(id, {textContent: '', value: '', listeners: {}, addEventListener(name, callback) {this.listeners[name] = callback;}});
  }
  const settings = {enabled: false, autoText: false, browserLabel: 'auto', extraBlocked: ''};
  const version = versionFor(variant);
  const state = {result: {ok: false, saved: false, reason: 'paused', message: '当前浏览器的监测已暂停。', client_version: version}, messages: 0};
  const extensionApi = {runtime: {getManifest: () => ({version}), sendMessage: async () => {state.messages++; return state.result;}},
      storage: {local: {get: async () => ({...settings}), set: async updates => Object.assign(settings, updates)}},
      permissions: {contains: async () => false, request: async () => false, remove: async () => {}}};
  const namedBrowserElement = {tagName: 'SELECT', value: 'auto'};
  const namespaces = namespaceMode === 'browser-api' ? {browser: extensionApi} :
    namespaceMode === 'no-api' ? {browser: namedBrowserElement} : {browser: namedBrowserElement, chrome: extensionApi};
  const resets = [];
  const context = vm.createContext({document: {getElementById: id => elements.get(id)}, ...namespaces,
    fetch: async (url, options) => {
      if (options) resets.push({url, options});
      return {ok: true};
    },
  });
  const filename = path.join(browserRoot, variant, 'popup.js');
  vm.runInContext(fs.readFileSync(filename, 'utf8'), context, {filename});
  await new Promise(resolve => setImmediate(resolve));
  assert(elements.get('version').textContent.includes(version));
  if(namespaceMode === 'no-api') {
    assert(elements.get('status').textContent.includes('API 不可用'), 'Unavailable APIs show a recoverable status rather than a blank popup');
    for(const id of ['capture','auto','metadata','pause','revoke','browserLabel','blocked']) {
      assert.equal(elements.get(id).disabled, true);
    }
    return;
  }
  assert(elements.get('status').textContent.includes('已暂停'), 'Refresh must succeed despite a DOM global called browser');
  assert(elements.get('receiver').textContent.includes('已连接'));
  assert.equal(elements.get('browserLabel').value, 'auto');
  for(const id of ['capture','auto','metadata','pause','revoke']) {
    assert.equal(typeof elements.get(id).listeners.click, 'function', 'Mode/manual handlers must initialize');
  }
  assert.equal(typeof elements.get('browserLabel').listeners.change, 'function');
  elements.get('capture').listeners.click();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(settings.enabled, false, 'Diagnostic button must not enable monitoring');
  assert(elements.get('message').textContent.includes('已暂停'));
  state.result = {ok: false, saved: false, reason: 'receiverfailed', message: '接收器返回 HTTP 409；需要迁移。', client_version: version};
  await elements.get('metadata').listeners.click();
  assert.equal(settings.enabled, true);
  assert.equal(settings.autoText, false);
  assert(elements.get('message').textContent.includes('HTTP 409'), 'Mode buttons show the actual receiver result');
  const messages = state.messages;
  settings.autoText = true;
  await elements.get('revoke').listeners.click();
  assert.equal(settings.autoText, false);
  await elements.get('pause').listeners.click();
  assert.equal(settings.enabled, false);
  assert.equal(state.messages, messages, 'Revoking and pausing must not capture the tab');
  assert.equal(resets.length, 3, 'Metadata, revoke and pause each invalidate optional text');
  for (const {url, options} of resets) {
    assert.equal(url, 'http://127.0.0.1:8766/focus-content-reset');
    assert.equal(options.method, 'POST');
    assert.equal(options.headers['X-FocusBuddy-Source'], 'browser-extension-v1');
    assert.deepEqual(JSON.parse(options.body), {source:'browser_extension'});
  }
  state.result = {message: 'Old worker', client_version: '3.0.0'};
  await context.captureNow();
  if(variant !== 'extension_firefox') assert(elements.get('message').textContent.includes('后台版本与弹窗不一致'));
  state.result = undefined;
  await context.captureNow();
  assert(elements.get('message').textContent.includes(variant === 'extension_firefox' ? '扩展未返回结果' : '未收到采集结果'));
}

(async () => {
  await fastChromeHeartbeat();
  await recoverChromeHeartbeat();
  await chromeForegroundChanges();
  await privateChromePages();
  for (const variant of ['extension', 'extension_safari_source']) {
    const paused = load(variant);
    assert.equal((await paused.ready).reason, 'paused');
    assert.equal(paused.calls.query, 0, 'Paused worker startup does not inspect tabs');
    assert.equal(paused.calls.fetch.length, 0);
    assert.equal(paused.calls.alarmCreate, 0, 'Preserve an existing alarm');
    await Promise.all([paused.context.ensureAlarm(), paused.context.ensureAlarm()]);
    assert.equal(paused.calls.alarmCreate, 0);

    const startup = load(variant, {enabled: true, alarmExists: false});
    await Promise.all([startup.ready, startup.listeners.installed(), startup.listeners.startup()]);
    assert.equal(startup.calls.alarmCreate, 1, 'Initialize a missing alarm exactly once');
    assert.equal(startup.calls.fetch.length, 1, 'Worker/install/startup share one enabled startup sample');
    assert.equal(startup.calls.fetch[0].payload.domain, 'chatgpt.com');
    assert.equal(startup.calls.fetch[0].payload.url, 'https://chatgpt.com/');
    assert.equal(startup.calls.fetch[0].payload.content_allowed, false);
    assert.equal(startup.calls.scripts.length, 0, 'ChatGPT startup never reads chat content');
    assert.equal(startup.calls.fetch[0].payload.client_version, versionFor(variant));

    const test = load(variant);
    await test.ready;
    test.state.enabled = true;
    let callback;
    const pending = new Promise(resolve => {callback = resolve;});
    assert.equal(test.listeners.message({type: 'captureNow'}, {id: test.api.runtime.id,
      url: test.api.runtime.getURL('popup.html')}, callback), true);
    const result = await pending;
    assert.equal(result.reason, 'recorded');
    assert.equal(result.saved, true);
    assert.equal(result.client_version, versionFor(variant));
    assert.equal(result.ok, true);
    for (const sender of [undefined, {id: 'other', url: test.api.runtime.getURL('popup.html')},
      {id: test.api.runtime.id, url: 'https://chatgpt.com/'}]) {
      let rejected;
      assert.equal(test.listeners.message({type: 'captureNow'}, sender, value => {rejected = value;}), false);
      assert.equal(rejected.reason, 'blocked');
    }
    assert.equal(test.calls.fetch.length, 1, 'Reject spoofed message senders without a request');

    const branches = [
      [{enabled: false}, {}, 'paused'], [{enabled: true, noTabs: true}, {}, 'no_tab'],
      [{enabled: true}, {active: false}, 'inactive'], [{enabled: true, focused: false}, {}, 'background'],
      [{enabled: true}, {incognito: true}, 'incognito'], [{enabled: true}, {url: 'chrome://extensions/'}, 'internal'],
      [{enabled: true, extraBlocked: 'chatgpt.com'}, {}, 'blocked'],
      [{enabled: true, closed: true}, {}, 'no_tab'], [{enabled: true, networkError: true}, {}, 'receiverfailed'],
      [{enabled: true, httpStatus: 409}, {}, 'receiverfailed'], [{enabled: true, httpStatus: 500}, {}, 'receiverfailed'],
      [{enabled: true, receipt: {ok: false}}, {}, 'receiverfailed'], [{enabled: true, badJSON: true}, {}, 'receiverfailed'],
      [{enabled: true, hangs: true}, {}, 'timeout'], [{enabled: true, receipt: {ok: true, saved: false}}, {}, 'duplicate']
    ];
    for (const [settings, tabUpdates, expected] of branches) {
      const branch = load(variant);
      await branch.ready;
      Object.assign(branch.state, settings);
      Object.assign(branch.tab, tabUpdates);
      const outcome = await branch.context.captureCurrent('manual');
      assert.equal(outcome.reason, expected);
      assert.equal(outcome.saved, false);
      assert.equal(outcome.client_version, versionFor(variant));
      if (settings.httpStatus) assert(outcome.message.includes(String(settings.httpStatus)));
    }

    const retry = load(variant);
    await retry.ready;
    retry.state.enabled = true;
    retry.state.httpStatus = 500;
    assert.equal((await retry.context.captureTab(11, 'updated')).reason, 'receiverfailed');
    retry.state.httpStatus = 200;
    assert.equal((await retry.context.captureTab(11, 'updated')).reason, 'recorded');
    assert.equal((await retry.context.captureTab(11, 'updated')).reason, 'duplicate');
    assert.equal(retry.calls.fetch.length, 2, 'Failed deliveries never suppress the next attempt');

    for (const [afterScript, expected] of [
      [state => {state.enabled = false;}, 'paused'],
      [(state, tab) => {tab.url = 'https://chatgpt.com/';}, 'inactive'],
      [state => {state.focused = false;}, 'background']
    ]) {
      const raced = load(variant);
      await raced.ready;
      Object.assign(raced.state, {enabled: true, autoText: true, afterScript});
      raced.tab.url = 'https://example.com/lesson';
      assert.equal((await raced.context.captureTab(11, 'manual')).reason, expected);
      assert.equal(raced.calls.fetch.length, 0, 'Do not deliver stale/paused asynchronous captures');
    }
    const newVersion = load(variant, {version: '3.9.1'});
    assert.equal((await newVersion.ready).client_version, '3.9.1', 'Version is derived from the loaded manifest');
    const manifest = JSON.parse(fs.readFileSync(path.join(browserRoot, variant, 'manifest.json')));
    assert.equal(manifest.version, versionFor(variant));
    assert.deepEqual(manifest.permissions, ['tabs','storage','scripting','alarms']);
    assert.deepEqual(manifest.host_permissions, ['http://127.0.0.1:8766/*']);
    const html = fs.readFileSync(path.join(browserRoot, variant, 'popup.html'), 'utf8');
    assert(html.includes('id="capture"') && html.includes('id="version"'));
  }
  for(const variant of ['extension','extension_firefox','extension_safari_source']) {
    for(const namespaceMode of ['named-dom-global','browser-api','no-api']) await popupTest(variant, namespaceMode);
    const html = fs.readFileSync(path.join(browserRoot, variant, 'popup.html'), 'utf8');
    assert(html.includes('id="browserLabel"') && !html.includes('id="browser"'), 'DOM ids must not collide with browser API globals');
    assert(html.includes('for="browserLabel"'));
    assert.equal(JSON.parse(fs.readFileSync(path.join(browserRoot, variant, 'manifest.json'))).version,
      versionFor(variant));
  }
  console.log('PASS: Chromium fast metadata refresh, Chromium/Safari delivery/lifecycle and all three popup API namespaces.');
})().catch(error => {console.error(error); process.exitCode = 1;});
