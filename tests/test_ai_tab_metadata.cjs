const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const variants = ['extension', 'extension_safari_source'];
const textFields = ['page_h1', 'meta_description', 'visible_text_excerpt'];

async function load(variant, url, options = {}) {
  const state = {enabled: true, autoText: true, granted: true, focused: true, ...options};
  const requests = [];
  const scriptCalls = [];
  const permissionCalls = [];
  const tab = {id: 3, active: true, incognito: false, windowId: 2,
    url, title: 'FocusBuddy，"对话标题" 🚀'};
  const listener = {addListener() {}};
  const api = {
    storage: {local: {get: async () => ({enabled: state.enabled, autoText: state.autoText,
      browserLabel: state.browserLabel || 'auto', extraBlocked: state.extraBlocked || ''})}},
    tabs: {get: async () => tab, query: async () => [tab], onActivated: listener, onUpdated: listener},
    windows: {get: async () => ({focused: state.focused}), onFocusChanged: listener, WINDOW_ID_NONE: -1},
    permissions: {contains: async details => {permissionCalls.push(details); return state.granted;}},
    scripting: {executeScript: async details => {
      scriptCalls.push(details);
      return [{frameId: 0, result: {page_h1: 'Normal heading', meta_description: 'Normal summary', visible_text_excerpt: 'Normal page body'}}];
    }},
    alarms: {get: async () => ({name: 'focusbuddy_browser_heartbeat'}), create: async () => {}, onAlarm: listener},
    runtime: {getManifest: () => ({version: '3.2.1'}), onInstalled: listener, onStartup: listener, onMessage: listener},
  };
  const safari = variant === 'extension_safari_source';
  const navigator = safari
    ? {userAgent: 'Mozilla/5.0 Version/18.0 Safari/605.1.15'}
    : {userAgent: 'Mozilla/5.0 Chrome/140.0.0.0 Safari/537.36',
      userAgentData: {brands: [{brand: 'Chromium'}, {brand: 'Google Chrome'}]}};
  const context = vm.createContext({URL, navigator, AbortController, setTimeout, clearTimeout, [safari ? 'browser' : 'chrome']: api,
    console: {warn() {}}, fetch: async (endpoint, details) => {
      requests.push({endpoint, headers: details.headers, payload: JSON.parse(details.body)});
      return {ok: true, json: async () => ({ok: true, saved: true})};
    }});
  const filename = path.join(__dirname, '../data_collection/PC/browser', variant, 'background.js');
  vm.runInContext(fs.readFileSync(filename, 'utf8'), context, {filename});
  await vm.runInContext('workerReady', context);
  // The delivery suite exercises repeated ticks. This fixture tests one tab
  // at a time and must release its worker's timer before returning.
  context.stopFastHeartbeat?.();
  requests.length = 0;
  scriptCalls.length = 0;
  permissionCalls.length = 0;
  return {context, state, tab, requests, scriptCalls, permissionCalls};
}

(async () => {
  let cases = 0;
  for (const variant of variants) {
    for (const host of ['chatgpt.com', 'chat.openai.com', 'claude.ai', 'gemini.google.com']) {
      for (const autoText of [false, true]) {
        const test = await load(variant, `https://${host}/c/private-conversation-id?token=private-query#private-fragment`, {autoText});
        await test.context.captureTab(3, 'manual');
        assert.equal(test.requests.length, 1, `${host} should record title/base-service metadata`);
        const {endpoint, headers, payload} = test.requests[0];
        assert.equal(endpoint, 'http://127.0.0.1:8766/event');
        assert.equal(headers['X-FocusBuddy-Source'], 'browser-extension-v1');
        assert.equal(payload.source, 'browser_extension');
        assert.equal(payload.browser, variant === 'extension' ? 'chrome' : 'safari');
        assert.equal(payload.domain, host);
        assert.equal(payload.path, '/');
        assert.equal(payload.url, `https://${host}/`);
        assert.equal(payload.page_title, test.tab.title);
        assert.equal(payload.content_allowed, false);
        for (const field of textFields) assert.equal(payload[field], '');
        assert.equal(test.scriptCalls.length, 0, 'AI titles must not authorize any document/body read');
        assert.equal(test.permissionCalls.length, 0, 'AI metadata needs no text-access grant');
        assert(!JSON.stringify(payload).includes('private-'), 'Conversation IDs/query/fragments must not leak');
        cases++;
      }
    }
    for (const route of ['/auth', '/auth/login', '/login', '/log-in', '/signin', '/signup', '/account',
      '/settings/accounts', '/register', '/oauth/callback', '/password/reset', '/payment',
      '/%61%75%74%68', '/%E0%A4%A']) {
      const test = await load(variant, 'https://chatgpt.com' + route);
      await test.context.captureTab(3, 'manual');
      assert.equal(test.requests.length, 0, `Sensitive AI route remains blocked: ${route}`);
      assert.equal(test.scriptCalls.length, 0);
      cases++;
    }
    for (const host of ['auth.chatgpt.com', 'unknown.chatgpt.com', 'www.chatgpt.com',
      'unknown.chat.openai.com', 'unknown.claude.ai', 'unknown.gemini.google.com',
      'auth.openai.com', 'auth0.openai.com', 'accounts.openai.com', 'accounts.google.com',
      'mail.google.com', 'paypal.com', 'login.microsoftonline.com']) {
      const test = await load(variant, `https://${host}/`);
      await test.context.captureTab(3, 'manual');
      assert.equal(test.requests.length, 0, `Sensitive/unknown service host remains blocked: ${host}`);
      assert.equal(test.scriptCalls.length, 0);
      cases++;
    }
    for (const [host, extraBlocked] of [['chatgpt.com', 'chatgpt.com'], ['chat.openai.com', 'openai.com'],
      ['claude.ai', 'claude.ai'], ['gemini.google.com', 'google.com']]) {
      const test = await load(variant, `https://${host}/c/example`, {extraBlocked});
      await test.context.captureTab(3, 'manual');
      assert.equal(test.requests.length, 0, 'Custom exclusions must override AI metadata allowance');
      assert.equal(test.scriptCalls.length, 0);
      cases++;
    }
    const normal = await load(variant, 'https://example.com/lesson?query=private#fragment');
    await normal.context.captureTab(3, 'manual');
    assert.equal(normal.scriptCalls.length, 1, 'Normal sites retain permitted text collection');
    assert.equal(normal.requests[0].payload.content_allowed, true);
    assert.equal(normal.requests[0].payload.visible_text_excerpt, 'Normal page body');
    assert.equal(normal.requests[0].payload.url, 'https://example.com/lesson');
    assert.equal(normal.requests[0].payload.path, '/lesson');
    const metadata = await load(variant, 'https://example.com/lesson', {autoText: false});
    await metadata.context.captureTab(3, 'manual');
    assert.equal(metadata.scriptCalls.length, 0);
    assert.equal(metadata.requests[0].payload.content_allowed, false);
    const manualLabel = await load(variant, 'https://chatgpt.com/', {browserLabel: 'edge'});
    await manualLabel.context.captureTab(3, 'manual');
    assert.equal(manualLabel.requests[0].payload.browser, 'edge');
    const paused = await load(variant, 'https://chatgpt.com/', {enabled: false});
    await paused.context.captureTab(3, 'manual');
    assert.equal(paused.requests.length, 0);
    assert.equal(paused.scriptCalls.length, 0);
    const background = await load(variant, 'https://chatgpt.com/', {focused: false});
    await background.context.captureTab(3, 'manual');
    assert.equal(background.requests.length, 0);
    cases += 5;
  }
  console.log(`PASS: ${cases} AI-tab metadata/filter cases across Chromium and Safari; titles/browser source retained, conversation URLs and bodies excluded, normal-page collection unchanged.`);
})().catch(error => {console.error(error); process.exitCode = 1;});
