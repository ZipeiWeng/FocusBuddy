const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const script = path.join(__dirname, '../data_collection/PC/browser/extension_firefox/background.js');
const source = fs.readFileSync(script, 'utf8');
const pageFields = ['domain', 'path', 'url', 'page_title', 'page_h1', 'meta_description', 'visible_text_excerpt'];

function load(options = {}) {
  const state = {
    focused: true, hostAllowed: true, enabled: true, autoText: false,
    windowFocused: true, status: 200, runtimeName: 'Firefox', nativeStatus: 200,
    nativeContext: {surface: 'unknown', service: 'unknown', evidence: 'unavailable'},
    receipt: {ok: true, saved: true}, ...options,
  };
  const requests = [];
  const trackingRequests = [];
  const nativeRequests = [];
  const probes = [];
  const textReads = [];
  const warnings = [];
  const listeners = {};
  const tab = {id: 7, active: true, incognito: false, windowId: 2,
    url: 'https://example.com/lesson?query=private#fragment', title: 'Selected webpage'};
  const event = name => ({addListener: callback => {listeners[name] = callback;}});
  const api = {
    storage: {local: {get: async () => ({enabled: state.enabled, autoText: state.autoText,
      browserLabel: 'firefox', extraBlocked: state.extraBlocked || ''})}, onChanged: event('storageChanged')},
    tabs: {get: async tabId => {
      assert.equal(tabId, tab.id, 'Use sender.tab.id, never an id from message data');
      return {...tab};
    }, query: async () => [{...tab}], onActivated: event('activated'), onUpdated: event('updated')},
    windows: {get: async () => ({focused: state.windowFocused}),
      WINDOW_ID_NONE: -1, onFocusChanged: event('windowFocused')},
    permissions: {contains: async () => state.hostAllowed},
    scripting: {executeScript: async details => {
      assert.equal(details.target.tabId, tab.id);
      if (details.func.name === 'installFocusWatcherAndProbe') {
        assert.deepEqual(Array.from(details.target.frameIds), [0]);
        probes.push(details);
        if (!state.hostAllowed || state.failProbeAt === probes.length) throw Error('Missing host permission');
        return [{frameId: 0, result: {focused: state.focused}}];
      }
      assert.equal(details.func.name, 'extractVisibleText');
      textReads.push(details);
      if (state.afterText) state.afterText(state, tab);
      return [{frameId: 0, result: {page_h1: 'Heading', meta_description: 'Summary', visible_text_excerpt: 'Synthetic text'}}];
    }},
    alarms: {get: async () => ({name: 'focusbuddy_browser_heartbeat'}), create: async () => {}, onAlarm: event('alarm')},
    runtime: {id: 'focusbuddy-iot@local.test', getManifest: () => ({version: '3.2.0'}), getBrowserInfo: async () => ({name: state.runtimeName}), onInstalled: event('installed'),
      onStartup: event('startup'), onMessage: event('message')},
  };
  const context = vm.createContext({URL, browser: api, AbortController,
    // These tests call captureTab directly; lifecycle warm-up has separate tests.
    setTimeout: (callback, delay) => {if (delay === 0) return 0; assert.equal(delay, 3000); return setTimeout(callback, 10);}, clearTimeout,
    navigator: {userAgent: 'Firefox/140.0'}, console: {warn: (...args) => warnings.push(args)},
    fetch: async (url, details) => {
      if (url.endsWith('/tracking-status')) {
        trackingRequests.push({url, payload: JSON.parse(details.body), details});
        return {ok: true, status: 200};
      }
      if (url.endsWith('/focus-context')) {
        nativeRequests.push({url, details});
        if (state.nativeOffline) throw Error('Native helper unavailable');
        if (state.nativeHangs) return new Promise((resolve, reject) => {
          details.signal.addEventListener('abort', () => reject(Error('Aborted')));
        });
        if (state.afterNative) state.afterNative(state, tab);
        return {ok: state.nativeStatus === 200, json: async () => state.nativeContext};
      }
      requests.push({url, payload: JSON.parse(details.body)});
      return {ok: state.status === 200, status: state.status, json: async () => state.receipt};
    },
  });
  vm.runInContext(source, context, {filename: script});
  return {context, state, tab, requests, trackingRequests, nativeRequests, probes, textReads, warnings, listeners, api};
}

function assertUnfocused(payload) {
  assert.equal(payload.event_type, 'page_unfocused');
  assert.equal(payload.content_allowed, false);
  for (const field of pageFields) assert.equal(payload[field], '', `Unfocused ${field} must be blank`);
}

async function settle() {await new Promise(resolve => setImmediate(resolve));}

(async () => {
  const focused = load({autoText: true});
  await focused.context.captureTab(7, 'manual');
  assert.equal(focused.probes.length, 2, 'Probe before extraction and immediately before send');
  assert.equal(focused.textReads.length, 1);
  assert.equal(focused.requests[0].payload.event_type, 'manual');
  assert.equal(focused.requests[0].payload.content_allowed, true);
  assert.equal(focused.requests[0].payload.url, 'https://example.com/lesson');

  const sidebar = load({focused: false, autoText: true});
  await sidebar.context.captureTab(7, 'heartbeat');
  assert.equal(sidebar.textReads.length, 0, 'Unfocused pages must never have text extracted');
  assertUnfocused(sidebar.requests[0].payload);
  sidebar.state.focused = true;
  await sidebar.context.captureTab(7, 'page_focused');
  assert.equal(sidebar.requests[1].payload.event_type, 'page_focused');
  assert.equal(sidebar.requests[1].payload.domain, 'example.com');
  sidebar.state.focused = false;
  await sidebar.context.captureTab(7, 'page_unfocused');
  assertUnfocused(sidebar.requests[2].payload);
  assert.equal(sidebar.requests.length, 3, 'Rapid loss/gain/loss boundaries must not deduplicate each other');

  const metadataOnly = load();
  await metadataOnly.context.captureTab(7, 'heartbeat');
  assert.equal(metadataOnly.probes.length, 2, 'Existing permission can verify metadata-only mode');
  assert.equal(metadataOnly.textReads.length, 0);
  assert.equal(metadataOnly.requests[0].payload.event_type, 'heartbeat');

  for (const host of ['chatgpt.com', 'chat.openai.com', 'claude.ai', 'gemini.google.com']) {
    const aiTab = load({focused: true, autoText: true});
    aiTab.tab.url = `https://${host}/c/synthetic-conversation?private=query#fragment`;
    aiTab.tab.title = '课程研究与规划 - ChatGPT';
    await aiTab.context.captureTab(7, 'heartbeat');
    assert.equal(aiTab.requests.length, 1, 'AI tabs must no longer be dropped by the default blocklist');
    const payload = aiTab.requests[0].payload;
    assert.equal(payload.domain, host);
    assert.equal(payload.path, '/');
    assert.equal(payload.url, `https://${host}/`);
    assert.equal(payload.page_title, aiTab.tab.title);
    assert.equal(payload.content_allowed, false);
    assert.equal(aiTab.textReads.length, 0, 'AI conversation bodies must not be extracted');
    for (const field of ['page_h1', 'meta_description', 'visible_text_excerpt']) assert.equal(payload[field], '');
  }
  const customAiBlock = load({extraBlocked: 'chatgpt.com', autoText: true});
  customAiBlock.tab.url = 'https://chatgpt.com/c/synthetic-conversation';
  await customAiBlock.context.captureTab(7, 'heartbeat');
  assert.equal(customAiBlock.requests.length, 0, 'A custom AI-site exclusion still wins');
  assert.equal(customAiBlock.textReads.length, 0);

  const denied = load({hostAllowed: false, autoText: true});
  await denied.context.captureTab(7, 'heartbeat');
  const candidate = denied.requests[0].payload;
  assert.equal(candidate.event_type, 'focus_unverified');
  assert.equal(candidate.domain, 'example.com', 'Unverified metadata is only a selected-tab candidate');
  assert.equal(candidate.content_allowed, false);
  for (const field of ['page_h1', 'meta_description', 'visible_text_excerpt']) assert.equal(candidate[field], '');
  assert.equal(denied.textReads.length, 0);
  assert.equal(denied.warnings.length, 1, 'Warn once instead of flooding on both probes');
  denied.state.hostAllowed = true;
  denied.state.focused = false;
  await denied.context.captureTab(7, 'updated');
  assertUnfocused(denied.requests[1].payload);
  denied.state.focused = true;
  await denied.context.captureTab(7, 'page_focused');
  assert.equal(denied.requests[2].payload.event_type, 'page_focused');

  const lostDuringRead = load({autoText: true, afterText: state => {state.focused = false;}});
  await lostDuringRead.context.captureTab(7, 'heartbeat');
  assert.equal(lostDuringRead.textReads.length, 1);
  assertUnfocused(lostDuringRead.requests[0].payload);

  const revokedDuringRead = load({autoText: true, afterText: state => {state.hostAllowed = false;}});
  await revokedDuringRead.context.captureTab(7, 'heartbeat');
  assert.equal(revokedDuringRead.requests[0].payload.event_type, 'focus_unverified');
  assert.equal(revokedDuringRead.requests[0].payload.visible_text_excerpt, '');
  assert.equal(revokedDuringRead.requests[0].payload.content_allowed, false);

  const navigated = load({autoText: true, afterText: (state, tab) => {tab.url = 'https://chatgpt.com/';}});
  await navigated.context.captureTab(7, 'heartbeat');
  assert.equal(navigated.requests.length, 0, 'Do not send stale metadata after navigation');
  assert.equal(navigated.probes.length, 1, 'Do not probe a newly blocked destination');

  const background = load({autoText: true, afterText: state => {state.windowFocused = false;}});
  await background.context.captureTab(7, 'heartbeat');
  assert.equal(background.requests.length, 0, 'Window focus is rechecked after extraction');

  for (const url of ['https://chatgpt.com/auth/login', 'https://accounts.google.com/', 'about:preferences']) {
    const blocked = load({autoText: true});
    blocked.tab.url = url;
    await blocked.context.captureTab(7, 'manual');
    assert.equal(blocked.probes.length, 0);
    assert.equal(blocked.textReads.length, 0);
    assert.equal(blocked.requests.length, 0);
  }
  const customBlocked = load({extraBlocked: 'example.com'});
  await customBlocked.context.captureTab(7, 'manual');
  assert.equal(customBlocked.probes.length, 0);

  const senderTest = load({focused: false});
  const validSender = {id: senderTest.api.runtime.id, frameId: 0, tab: {id: 7}};
  for (const sender of [undefined, {...validSender, id: 'another-extension'},
    {...validSender, frameId: 1}, {...validSender, tab: {id: '7'}}, {...validSender, tab: undefined}]) {
    senderTest.listeners.message({type: 'focusbuddyPageFocus', focused: false, tabId: 99}, sender);
  }
  senderTest.listeners.message({type: 'focusbuddyPageFocus', focused: 'false'}, validSender);
  await settle();
  assert.equal(senderTest.probes.length, 0, 'Reject spoofed/non-top-frame messages');
  senderTest.listeners.message({type: 'focusbuddyPageFocus', focused: false, tabId: 99}, validSender);
  await settle();
  assertUnfocused(senderTest.requests[0].payload);
  senderTest.state.focused = true;
  senderTest.listeners.message({type: 'focusbuddyPageFocus', focused: false}, validSender);
  await settle();
  assert.equal(senderTest.requests[1].payload.event_type, 'page_focused', 'Re-probe instead of trusting a stale message boolean');

  const retry = load();
  retry.state.status = 500;
  await retry.context.captureTab(7, 'updated');
  retry.state.status = 200;
  await retry.context.captureTab(7, 'updated');
  assert.equal(retry.requests.length, 2, 'Failed writes must allow immediate retry');

  const priority = load({receipt: {ok: true, saved: false, reason: 'interaction_priority'}});
  const priorityResult = await priority.context.captureTab(7, 'updated');
  assert.equal(priorityResult.recorded, false);
  assert.equal(priorityResult.saved, false);
  assert.equal(priorityResult.reason, 'interaction_priority');
  assert(priorityResult.message.includes('实际侧栏/页面交互优先'));
  priority.state.receipt = {ok: true, saved: true};
  assert.equal((await priority.context.captureTab(7, 'updated')).recorded, true);
  assert.equal(priority.requests.length, 2, 'Priority-skipped candidates must not suppress a later valid attempt');
  const invalidReceipt = load({receipt: {ok: true}});
  assert.equal((await invalidReceipt.context.captureTab(7, 'manual')).reason, 'invalid_acknowledgement');
  const duplicateReceipt = load({receipt: {ok: true, saved: false}});
  assert.equal((await duplicateReceipt.context.captureTab(7, 'manual')).recorded, false);

  const interaction = load();
  const interactionSender = {id: interaction.api.runtime.id, frameId: 0,
    tab: {id: 7}, url: interaction.tab.url};
  const interactionTime = new Date(Date.now() - 500).toISOString();
  await interaction.listeners.message({type: 'focusbuddyPageInteraction',
    interaction_at_utc: interactionTime, tabId: 999}, interactionSender);
  assert.equal(interaction.requests.length, 1);
  assert.equal(interaction.requests[0].payload.event_type, 'page_interaction');
  assert.equal(interaction.requests[0].payload.event_at_utc, interactionTime, 'Preserve actual interaction time for callback ordering');
  assert.equal(interaction.textReads.length, 0, 'Metadata mode adds no page-content read');

  for (const invalidTime of [undefined, null, 123, '', 'not-a-time',
    new Date(Date.now() - 3000).toISOString(), new Date(Date.now() + 10000).toISOString()]) {
    const invalid = load();
    await invalid.listeners.message({type: 'focusbuddyPageInteraction', interaction_at_utc: invalidTime},
      {id: invalid.api.runtime.id, frameId: 0, tab: {id: 7}, url: invalid.tab.url});
    assert.equal(invalid.requests.length, 0);
    assert.equal(invalid.probes.length, 0, 'Reject stale/future/malformed markers before reading the page');
  }
  for (const senderOverrides of [{id: 'another-extension'}, {frameId: 1}, {tab: {id: '7'}},
    {tab: undefined}, {url: 'https://another.example/'}]) {
    const invalid = load();
    await invalid.listeners.message({type: 'focusbuddyPageInteraction', interaction_at_utc: new Date().toISOString()},
      {id: invalid.api.runtime.id, frameId: 0, tab: {id: 7}, url: invalid.tab.url, ...senderOverrides});
    assert.equal(invalid.requests.length, 0, 'Reject spoofed sender, frame, tab and stale document URL');
  }
  for (const state of [{enabled: false}, {windowFocused: false}, {focused: false}, {hostAllowed: false}]) {
    const unavailable = load(state);
    await unavailable.listeners.message({type: 'focusbuddyPageInteraction', interaction_at_utc: new Date().toISOString()},
      {id: unavailable.api.runtime.id, frameId: 0, tab: {id: 7}, url: unavailable.tab.url});
    assert.equal(unavailable.requests.length, 0, 'Only an enabled, focused main page can emit interaction evidence');
  }
  const keyboardAi = load({autoText: true});
  keyboardAi.tab.url = 'https://chatgpt.com/c/private-id?private=token';
  await keyboardAi.listeners.message({type: 'focusbuddyPageInteraction', interaction_at_utc: new Date().toISOString()},
    {id: keyboardAi.api.runtime.id, frameId: 0, tab: {id: 7}, url: keyboardAi.tab.url});
  assert.equal(keyboardAi.requests[0].payload.event_type, 'page_interaction');
  assert.equal(keyboardAi.requests[0].payload.url, 'https://chatgpt.com/');
  assert.equal(keyboardAi.requests[0].payload.content_allowed, false);
  assert.equal(keyboardAi.textReads.length, 0, 'Keyboard activity never permits reading an AI conversation');
  const distinctMarkers = load();
  const markerSender = {id: distinctMarkers.api.runtime.id, frameId: 0, tab: {id: 7}, url: distinctMarkers.tab.url};
  for (const age of [1500, 500]) {
    await distinctMarkers.listeners.message({type: 'focusbuddyPageInteraction',
      interaction_at_utc: new Date(Date.now() - age).toISOString()}, markerSender);
  }
  assert.equal(distinctMarkers.requests.length, 2, 'Separate trusted interaction timestamps are not ordinary duplicate updates');

  const nativeSample = overrides => ({surface: 'sidebar', service: 'chatgpt',
    evidence: 'focused_sidebar_web_area', sampled_at_utc: new Date().toISOString(), ...overrides});
  const native = load({focused: false, autoText: true, nativeContext: nativeSample({
    url: 'https://chatgpt.com/c/private-conversation', domain: 'malicious.example',
    page_title: 'Do not trust endpoint page data', visible_text_excerpt: 'Private conversation'
  })});
  await native.context.captureTab(7, 'heartbeat');
  const namedSidebar = native.requests[0].payload;
  assert.equal(namedSidebar.event_type, 'sidebar_activity');
  assert.equal(namedSidebar.domain, 'chatgpt.com');
  assert.equal(namedSidebar.path, '/');
  assert.equal(namedSidebar.url, 'https://chatgpt.com/');
  assert.equal(namedSidebar.page_title, 'ChatGPT (Firefox sidebar)');
  assert.equal(namedSidebar.content_allowed, false);
  for (const field of ['page_h1', 'meta_description', 'visible_text_excerpt']) assert.equal(namedSidebar[field], '');
  assert.equal(native.textReads.length, 0, 'A confirmed sidebar never authorizes conversation extraction');
  assert.equal(native.nativeRequests[0].details.method, 'GET');
  assert.equal(native.nativeRequests[0].details.cache, 'no-store');
  assert.equal(native.nativeRequests[0].details.headers['X-FocusBuddy-Source'], 'browser-extension-v1');

  const titleCases = [
    ['Discuss "FocusBuddy", 第二天 🚀', 'Discuss "FocusBuddy", 第二天 🚀'],
    ['  标题\r\n含\t控制\u0000字符\u007f\u0085与\u2028换行  ', '标题 含 控制 字符 与 换行'],
    ['', 'ChatGPT (Firefox sidebar)'], [' \n\t ', 'ChatGPT (Firefox sidebar)'],
    [null, 'ChatGPT (Firefox sidebar)'], [123, 'ChatGPT (Firefox sidebar)'],
    [['Do not stringify conversation data'], 'ChatGPT (Firefox sidebar)'],
    [{private_body: 'Do not stringify conversation data'}, 'ChatGPT (Firefox sidebar)'],
    ['🚀'.repeat(260), '🚀'.repeat(250)]
  ];
  for (const [conversation_title, expected] of titleCases) {
    const titled = load({focused: false, autoText: true, nativeContext: nativeSample({conversation_title,
      url: 'https://chatgpt.com/c/private-conversation', domain: 'untrusted.example',
      page_title: 'Not the verified conversation_title', visible_text_excerpt: 'Private body'})});
    await titled.context.captureTab(7, 'heartbeat');
    const payload = titled.requests[0].payload;
    assert.equal(payload.page_title, expected, 'Accept only bounded/sanitized native conversation_title');
    assert.equal(payload.domain, 'chatgpt.com', 'Title never changes the verified service identity');
    assert.equal(payload.path, '/');
    assert.equal(payload.url, 'https://chatgpt.com/');
    assert.equal(payload.content_allowed, false);
    for (const field of ['page_h1', 'meta_description', 'visible_text_excerpt']) assert.equal(payload[field], '');
    assert.equal(titled.textReads.length, 0);
  }

  const titleCannotIdentifyService = load({focused: false, nativeContext: nativeSample({
    service: 'unknown', conversation_title: 'ChatGPT — A private conversation'})});
  await titleCannotIdentifyService.context.captureTab(7, 'heartbeat');
  assertUnfocused(titleCannotIdentifyService.requests[0].payload);
  const staleTitle = load({focused: false, nativeContext: nativeSample({
    sampled_at_utc: new Date(Date.now() - 10000).toISOString(), conversation_title: 'Must not be used'})});
  await staleTitle.context.captureTab(7, 'heartbeat');
  assertUnfocused(staleTitle.requests[0].payload);
  const mainCandidateTitle = load({focused: true, nativeContext: nativeSample({conversation_title: 'Not in the main tab'})});
  await mainCandidateTitle.context.captureTab(7, 'heartbeat');
  assert.equal(mainCandidateTitle.requests[0].payload.page_title, 'Selected webpage');
  assert.equal(mainCandidateTitle.nativeRequests.length, 0, 'Native titles are not used for focused main tabs');

  for (const [service, domain, title] of [
    ['claude', 'claude.ai', 'Claude'], ['gemini', 'gemini.google.com', 'Gemini'],
    ['copilot', 'copilot.microsoft.com', 'Copilot'], ['mistral', 'chat.mistral.ai', 'Mistral']
  ]) {
    const known = load({focused: false, nativeContext: nativeSample({service})});
    await known.context.captureTab(7, 'heartbeat');
    assert.equal(known.requests[0].payload.domain, domain);
    assert.equal(known.requests[0].payload.page_title, `${title} (Firefox sidebar)`);
  }

  for (const invalid of [
    null, {}, nativeSample({surface: 'main_tab'}), nativeSample({service: 'unknown'}),
    nativeSample({service: '__proto__'}), nativeSample({evidence: 'window_title_guess'}),
    nativeSample({sampled_at_utc: undefined}), nativeSample({sampled_at_utc: 'not-a-time'}),
    nativeSample({sampled_at_utc: new Date(Date.now() - 10000).toISOString()}),
    nativeSample({sampled_at_utc: new Date(Date.now() + 10000).toISOString()})
  ]) {
    const uncertain = load({focused: false, nativeContext: invalid});
    await uncertain.context.captureTab(7, 'heartbeat');
    assertUnfocused(uncertain.requests[0].payload);
  }
  for (const unavailable of [{nativeOffline: true}, {nativeStatus: 503}, {nativeHangs: true}]) {
    const uncertain = load({focused: false, ...unavailable});
    await uncertain.context.captureTab(7, 'heartbeat');
    assertUnfocused(uncertain.requests[0].payload);
  }

  const deniedNative = load({hostAllowed: false, autoText: true, nativeContext: nativeSample()});
  await deniedNative.context.captureTab(7, 'heartbeat');
  assert.equal(deniedNative.requests[0].payload.event_type, 'sidebar_activity');
  assert.equal(deniedNative.textReads.length, 0);
  const excludedService = load({focused: false, extraBlocked: 'chatgpt.com', nativeContext: nativeSample()});
  await excludedService.context.captureTab(7, 'heartbeat');
  assertUnfocused(excludedService.requests[0].payload);

  const blockedMain = load({autoText: true, nativeContext: nativeSample()});
  blockedMain.tab.url = 'https://accounts.google.com/private-account';
  await blockedMain.context.captureTab(7, 'heartbeat');
  assert.equal(blockedMain.probes.length, 0, 'Never inject into a blocked main page');
  assert.equal(blockedMain.textReads.length, 0);
  assert.equal(blockedMain.requests[0].payload.url, 'https://chatgpt.com/');

  const paused = load({enabled: false, nativeContext: nativeSample()});
  await paused.context.captureTab(7, 'heartbeat');
  assert.equal(paused.nativeRequests.length, 0, 'Paused monitoring makes no native focus request');
  assert.equal(paused.requests.length, 0);
  const otherBrowser = load({focused: false, runtimeName: 'Chromium', nativeContext: nativeSample()});
  await otherBrowser.context.captureTab(7, 'heartbeat');
  assert.equal(otherBrowser.nativeRequests.length, 0, 'Manual Firefox source labels are not proof of a Firefox runtime');

  const refocusedDuringNative = load({focused: false, nativeContext: nativeSample(),
    afterNative: state => {state.focused = true;}});
  await refocusedDuringNative.context.captureTab(7, 'heartbeat');
  assert.equal(refocusedDuringNative.requests[0].payload.event_type, 'heartbeat');
  assert.equal(refocusedDuringNative.requests[0].payload.domain, 'example.com');
  for (const afterNative of [state => {state.windowFocused = false;},
    (state, tab) => {tab.active = false;}, (state, tab) => {tab.url = 'https://other.example/';}]) {
    const raced = load({focused: false, nativeContext: nativeSample(), afterNative});
    await raced.context.captureTab(7, 'heartbeat');
    assert.equal(raced.requests.length, 0, 'Recheck active tab/window/URL after native request');
  }

  // Execute the actual injected watcher in an isolated simulated page.
  const pageListeners = {};
  const timers = new Map();
  const messages = [];
  let pageFocused = true;
  let pageClock = Date.now();
  let timerId = 0;
  const document = {visibilityState: 'visible', hasFocus: () => pageFocused,
    addEventListener: (name, callback) => {assert(!pageListeners[name]); pageListeners[name] = callback;}};
  Object.defineProperty(document, 'body', {get() {throw Error('Focus watcher must not read page content');}});
  class PageDate extends Date {static now() {return pageClock;}}
  const pageContext = vm.createContext({document, Date: PageDate,
    location: {href: 'https://example.com/lesson'},
    window: {addEventListener: (name, callback) => {assert(!pageListeners[name]); pageListeners[name] = callback;}},
    browser: {runtime: {sendMessage: async message => {messages.push(message);}}},
    setTimeout: (callback, delay) => {assert.equal(delay, 100); timers.set(++timerId, callback); return timerId;},
    clearTimeout: id => timers.delete(id),
  });
  vm.runInContext(`globalThis.probe = ${focused.context.installFocusWatcherAndProbe.toString()}`, pageContext);
  assert.equal(pageContext.probe('https://example.com/lesson').focused, true);
  assert.equal(pageContext.probe('https://example.com/lesson').focused, true);
  assert.equal(pageContext.probe('https://other.example/'), null);
  assert.equal(Object.keys(pageListeners).length, 4, 'Focus and keyboard marker installation is idempotent');
  const flush = () => {const queued = [...timers.values()]; timers.clear(); for (const callback of queued) callback();};
  pageFocused = false;
  pageListeners.blur();
  pageListeners.visibilitychange();
  flush();
  assert.equal(messages.length, 1, 'Debounce a burst into one focus change');
  assert.deepEqual(Object.keys(messages[0]), ['type', 'focused']);
  assert.equal(messages[0].focused, false);
  pageListeners.blur(); flush();
  assert.equal(messages.length, 1, 'Unchanged focus sends no repeated message');
  pageFocused = true;
  pageListeners.focus(); flush();
  assert.equal(messages[1].focused, true);
  document.visibilityState = 'hidden';
  pageListeners.visibilitychange(); flush();
  assert.equal(messages[2].focused, false);

  document.visibilityState = 'visible';
  pageFocused = true;
  const trustedKeyboardEvent = {isTrusted: true};
  for (const field of ['key', 'code', 'value', 'target', 'repeat', 'keyCode', 'charCode']) {
    Object.defineProperty(trustedKeyboardEvent, field, {get() {throw Error('Must not inspect keyboard or input data');}});
  }
  const keyboardMessages = () => messages.filter(message => message.type === 'focusbuddyPageInteraction');
  pageListeners.keydown({isTrusted: false});
  pageListeners.keydown({});
  assert.equal(keyboardMessages().length, 0, 'Synthetic/untrusted events never become user-interaction evidence');
  pageListeners.keydown(trustedKeyboardEvent);
  assert.equal(keyboardMessages().length, 1);
  assert.deepEqual(Object.keys(keyboardMessages()[0]), ['type', 'interaction_at_utc']);
  assert.equal(keyboardMessages()[0].interaction_at_utc, new Date(pageClock).toISOString());
  pageListeners.keydown(trustedKeyboardEvent);
  pageClock += 999;
  pageListeners.keydown(trustedKeyboardEvent);
  assert.equal(keyboardMessages().length, 1, 'Throttle repeated trusted keydown events to one marker per second');
  pageClock += 1;
  pageListeners.keydown(trustedKeyboardEvent);
  assert.equal(keyboardMessages().length, 2);
  pageClock += 1000;
  pageFocused = false;
  pageListeners.keydown(trustedKeyboardEvent);
  document.visibilityState = 'hidden';
  pageFocused = true;
  pageListeners.keydown(trustedKeyboardEvent);
  assert.equal(keyboardMessages().length, 2, 'Hidden/unfocused documents cannot emit keyboard interaction evidence');

  console.log('PASS: Firefox trusted keydown-only interaction markers without key/input reads, sender/time/focus validation, priority receipts, focus/sidebar metadata guards, races and retries.');
})().catch(error => {console.error(error); process.exitCode = 1;});
