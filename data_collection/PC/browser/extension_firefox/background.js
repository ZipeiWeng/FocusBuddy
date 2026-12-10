// FocusBuddy Browser Sensor 3.2 (Firefox, local-only)
// The user must opt in via popup; only the active, focused tab is recorded.
const api = typeof browser !== 'undefined' ? browser : chrome;
const ENDPOINT = 'http://127.0.0.1:8766/event';
const FOCUS_CONTEXT_ENDPOINT = 'http://127.0.0.1:8766/focus-context';
const TRACKING_STATUS_ENDPOINT = 'http://127.0.0.1:8766/tracking-status';
const CLIENT_VERSION = api.runtime.getManifest?.().version || '3.2.1';
const ALARM_NAME = 'focusbuddy_browser_heartbeat';
const recent = new Map();
const focusWarnings = new Set();
const SKIP_HOSTS = [
  'mail.google.com', 'gmail.com', 'outlook.live.com', 'outlook.office.com',
  'outlook.office365.com', 'login.microsoftonline.com', 'accounts.google.com',
  'web.whatsapp.com', 'web.telegram.org', 'discord.com', 'paypal.com',
  'icloud.com', 'chatgpt.com', 'chat.openai.com', 'claude.ai',
  'gemini.google.com', 'wise.com', 'revolut.com', 'monzo.com',
  'login.live.com', 'account.microsoft.com', 'myaccount.google.com',
  'drive.google.com', 'docs.google.com',
  'auth.openai.com', 'auth0.openai.com', 'accounts.openai.com'
];
const AI_METADATA_HOSTS = ['chatgpt.com', 'chat.openai.com', 'claude.ai', 'gemini.google.com'];
const SKIP_PARTS = ['bank', 'payment', 'checkout', 'signin', 'password', 'wallet', 'billing', 'oauth', 'authenticate'];
const BROWSERS = ['chrome', 'edge', 'brave', 'opera', 'vivaldi', 'firefox', 'safari', 'chromium', 'other'];
const SETTINGS = {enabled:false, autoText:false, browserLabel:'auto', extraBlocked:''};
let trackingStatusQueue = Promise.resolve();
const SIDEBAR_SERVICES = {
  chatgpt: {domain: 'chatgpt.com', title: 'ChatGPT'},
  claude: {domain: 'claude.ai', title: 'Claude'},
  gemini: {domain: 'gemini.google.com', title: 'Gemini'},
  copilot: {domain: 'copilot.microsoft.com', title: 'Copilot'},
  mistral: {domain: 'chat.mistral.ai', title: 'Mistral'}
};

// The receiver's native sidebar monitor gets only a short opt-in lease, never
// URLs, titles or page text. Serialize updates so an old enabled request cannot
// arrive after the user has paused monitoring.
function syncTrackingStatus() {
  trackingStatusQueue = trackingStatusQueue.catch(() => {}).then(async () => {
    try {
      const info = await api.runtime.getBrowserInfo?.();
      if (!/^firefox/i.test(info?.name || '')) return false;
      const settings = await api.storage.local.get(SETTINGS);
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 3000);
      try {
        const response = await fetch(TRACKING_STATUS_ENDPOINT, {
          method: 'POST',
          headers: {'Content-Type': 'application/json', 'X-FocusBuddy-Source': 'browser-extension-v1'},
          body: JSON.stringify({source: 'browser_extension', browser: 'firefox',
            enabled: settings.enabled === true, extra_blocked: String(settings.extraBlocked || ''),
            client_version: CLIENT_VERSION}),
          signal: controller.signal
        });
        if (!response.ok) console.warn('FocusBuddy Firefox tracking status was not accepted by the local receiver.');
        return response.ok;
      } finally {
        clearTimeout(timeout);
      }
    } catch (_) {
      console.warn('FocusBuddy Firefox tracking status could not reach the local receiver.');
      return false;
    }
  });
  return trackingStatusQueue;
}

function skipped(reason, message) {return {ok:false, reason, message};}
async function inferBrowser() {
  // Firefox exposes its identity directly; no additional permission is needed.
  try {
    const info = await api.runtime.getBrowserInfo?.();
    if (/^firefox/i.test(info?.name || '')) return 'firefox';
  } catch (_) { /* Optional API; use the remaining local browser signals. */ }
  const ua = navigator.userAgent || '';
  if (/(?:Firefox|FxiOS)\//i.test(ua) && !/SeaMonkey\//i.test(ua)) return 'firefox';
  if (/(?:Edg|EdgA|EdgiOS|Edge)\//i.test(ua)) return 'edge';
  if (/(?:OPR|Opera|OPiOS)\//i.test(ua)) return 'opera';
  if (/Vivaldi\//i.test(ua)) return 'vivaldi';
  if (/(?:^|[\s;])Brave(?:\/|\s|$)/i.test(ua)) return 'brave';
  // Brave normally shares Chrome's UA string. Check its own signal first.
  try {
    if (await navigator.brave?.isBrave?.()) return 'brave';
  } catch (_) { /* Some browser privacy modes omit or block this signal. */ }
  const brands = Array.isArray(navigator.userAgentData?.brands)
    ? navigator.userAgentData.brands.map(item => String(item.brand).toLowerCase()) : [];
  if (brands.includes('microsoft edge')) return 'edge';
  if (brands.includes('brave')) return 'brave';
  if (brands.some(brand => brand === 'opera' || brand === 'opera gx')) return 'opera';
  if (brands.includes('vivaldi')) return 'vivaldi';
  if (brands.includes('google chrome') || /CriOS\//i.test(ua)) return 'chrome';
  // Chromium derivatives also contain "Chrome/"; do not call them Chrome
  // unless the product brand confirms it. Users can set an explicit label.
  if (brands.includes('chromium') || /(?:Chromium|Chrome)\//i.test(ua)) return 'chromium';
  if (/Version\//i.test(ua) && /Safari\//i.test(ua)) return 'safari';
  return 'other';
}
function metadataOnlySite(url) {
  return AI_METADATA_HOSTS.includes(url.hostname.toLowerCase());
}
function blockedSite(url, custom) {
  const host = url.hostname.toLowerCase();
  const path = url.pathname.toLowerCase();
  const extras = String(custom || '').toLowerCase().split(/[\s,;]+/).filter(Boolean);
  const defaultBlocked = SKIP_HOSTS.some(x => (host === x || host.endsWith('.' + x)) &&
    !(host === x && AI_METADATA_HOSTS.includes(x)));
  if (defaultBlocked || extras.some(x => host === x || host.endsWith('.' + x)) ||
      SKIP_PARTS.some(x => host.includes(x) || path.includes(x))) return true;
  if (metadataOnlySite(url)) {
    let decodedPath;
    try {decodedPath = decodeURIComponent(path);} catch (_) {return true;}
    return /(?:^|\/)(?:auth|login|log-in|signin|sign-in|signup|sign-up|account|accounts|register|registration)(?:[\/.;]|$)/i.test(decodedPath);
  }
  return false;
}
// Executed only within the currently focused tab, after explicit user permission.
function extractVisibleText() {
  function clean(s, n) {return String(s || '').replace(/\s+/g,' ').trim().slice(0,n);}
  const h1 = clean([...document.querySelectorAll('h1')].slice(0,2)
    .map(x=>x.innerText).join(' | '),200);
  const meta = clean(document.querySelector('meta[name="description"]')?.content ||
                     document.querySelector('meta[property="og:description"]')?.content || '',300);
  // Never read form field values or editables. Still may include private on-page text.
  const root = document.querySelector('main, article, [role="main"]') || document.body;
  let bodyText = '';
  if (root) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        const el = node.parentElement;
        if (!el || !node.nodeValue?.trim()) return NodeFilter.FILTER_REJECT;
        if (el.closest('script,style,noscript,textarea,button,input,select,option,form,[contenteditable="true"],[role="textbox"], [aria-hidden="true"]')) return NodeFilter.FILTER_REJECT;
        if (getComputedStyle(el).display === 'none' || getComputedStyle(el).visibility === 'hidden') return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      }
    });
    while (walker.nextNode() && bodyText.length < 700) {
      bodyText += ' ' + walker.currentNode.nodeValue;
    }
  }
  return {page_h1:h1,meta_description:meta,visible_text_excerpt:clean(bodyText,600)};
}

// Runs in the permitted MAIN document only. No page text, keys or form values
// are read. A selected tab can remain active while a browser sidebar has focus.
function installFocusWatcherAndProbe(expectedUrl) {
  if (location.href !== expectedUrl) return null;
  const focused = () => document.visibilityState === 'visible' && document.hasFocus();
  if (!globalThis.__focusBuddyPageFocusV1) {
    const extensionApi = typeof browser !== 'undefined' ? browser : chrome;
    let previous = focused();
    let timer;
    const changed = () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        const current = focused();
        if (current === previous) return;
        previous = current;
        try {
          Promise.resolve(extensionApi.runtime.sendMessage({
            type: 'focusbuddyPageFocus', focused: current
          })).catch(() => {});
        } catch (_) { /* The extension may have been reloaded. */ }
      }, 100);
    };
    window.addEventListener('focus', changed);
    window.addEventListener('blur', changed);
    document.addEventListener('visibilitychange', changed);
    globalThis.__focusBuddyPageFocusV1 = true;
  }
  if (!globalThis.__focusBuddyPageInteractionV1) {
    const extensionApi = typeof browser !== 'undefined' ? browser : chrome;
    let lastInteraction = null;
    document.addEventListener('keydown', event => {
      // Only the fact of a trusted main-document keyboard interaction is used.
      // Never inspect key/code, an input target, or any typed/form value.
      if (event?.isTrusted !== true || !focused()) return;
      const now = Date.now();
      if (lastInteraction !== null && now - lastInteraction < 1000) return;
      lastInteraction = now;
      try {
        Promise.resolve(extensionApi.runtime.sendMessage({
          type: 'focusbuddyPageInteraction', interaction_at_utc: new Date(now).toISOString()
        })).catch(() => {});
      } catch (_) { /* The extension may have been reloaded. */ }
    }, true);
    globalThis.__focusBuddyPageInteractionV1 = true;
  }
  return {focused: focused()};
}

async function pageFocus(tabId, expectedUrl) {
  try {
    // Firefox enforces the existing host grant. This never requests access.
    const results = await api.scripting.executeScript({
      target: {tabId, frameIds: [0]},
      func: installFocusWatcherAndProbe,
      args: [expectedUrl]
    });
    const result = results.find(item => item.frameId === 0)?.result;
    if (typeof result?.focused === 'boolean') {
      focusWarnings.delete(tabId);
      return result.focused ? 'focused' : 'unfocused';
    }
  } catch (_) { /* Host permission absent, restricted page, or navigation. */ }
  if (!focusWarnings.has(tabId)) {
    console.warn('FocusBuddy: page focus cannot be verified; recording selected-tab metadata only, without page text.');
    focusWarnings.add(tabId);
  }
  return 'unverified';
}

async function confirmedSidebar(customBlocked) {
  try {
    const info = await api.runtime.getBrowserInfo?.();
    if (!/^firefox/i.test(info?.name || '')) return null;
  } catch (_) {return null;}
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 3000);
  try {
    const response = await fetch(FOCUS_CONTEXT_ENDPOINT, {
      method: 'GET', cache: 'no-store',
      headers: {'X-FocusBuddy-Source': 'browser-extension-v1'},
      signal: controller.signal
    });
    if (!response.ok) return null;
    const context = await response.json();
    if (!context || context.surface !== 'sidebar' ||
        context.evidence !== 'focused_sidebar_web_area' ||
        typeof context.service !== 'string' ||
        !Object.prototype.hasOwnProperty.call(SIDEBAR_SERVICES, context.service) ||
        typeof context.sampled_at_utc !== 'string' ||
        !/^\d{4}-\d{2}-\d{2}T.*(?:Z|[+-]\d{2}:\d{2})$/.test(context.sampled_at_utc)) return null;
    const age = Date.now() - Date.parse(context.sampled_at_utc);
    if (!Number.isFinite(age) || age < -1000 || age > 5000) return null;
    const service = SIDEBAR_SERVICES[context.service];
    const excluded = String(customBlocked || '').toLowerCase().split(/[\s,;]+/).filter(Boolean);
    if (excluded.some(host => service.domain === host || service.domain.endsWith('.' + host))) return null;
    // Only the verified sidebar's document title is additional metadata. Never
    // coerce objects/arrays or accept any endpoint-supplied page/body fields.
    const title = typeof context.conversation_title === 'string'
      ? context.conversation_title.replace(/[\u0000-\u001f\u007f-\u009f\u2028\u2029]/g, ' ')
        .replace(/\s+/g, ' ').trim() : '';
    return {...service, conversationTitle: Array.from(title).slice(0, 250).join('')};
  } catch (_) {return null;}
  finally {clearTimeout(timer);}
}

function sidebarMetadata(payload, service) {
  payload.event_type = 'sidebar_activity';
  payload.domain = service.domain;
  payload.path = '/';
  payload.url = 'https://' + service.domain + '/';
  payload.page_title = service.conversationTitle || service.title + ' (Firefox sidebar)';
  payload.content_allowed = false;
  for (const field of ['page_h1', 'meta_description', 'visible_text_excerpt']) payload[field] = '';
}

async function sameActivePage(tabId, expectedUrl) {
  const currentTab = await api.tabs.get(tabId);
  if (!currentTab?.active || currentTab.incognito || currentTab.url !== expectedUrl) return false;
  return Boolean((await api.windows.get(currentTab.windowId))?.focused);
}

function freshInteractionTime(timestamp) {
  if (typeof timestamp !== 'string' ||
      !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?Z$/.test(timestamp)) return false;
  const age = Date.now() - Date.parse(timestamp);
  return Number.isFinite(age) && age >= 0 && age <= 2000;
}

async function capturePageInteraction(message, sender) {
  if (sender?.id !== api.runtime.id || sender.frameId !== 0 ||
      !Number.isInteger(sender.tab?.id) || !freshInteractionTime(message.interaction_at_utc)) return;
  try {
    if (!(await api.storage.local.get(SETTINGS)).enabled) return;
    const tab = await api.tabs.get(sender.tab.id);
    if (!tab?.active || tab.incognito || !tab.url ||
        (typeof sender.url === 'string' && sender.url !== tab.url)) return;
    const url = new URL(tab.url);
    const settings = await api.storage.local.get(SETTINGS);
    if (!settings.enabled || !['http:', 'https:'].includes(url.protocol) ||
        blockedSite(url, settings.extraBlocked) ||
        !(await api.windows.get(tab.windowId))?.focused ||
        !freshInteractionTime(message.interaction_at_utc)) return;
    return await captureTab(tab.id, 'page_interaction', {eventAtUtc: message.interaction_at_utc});
  } catch (_) { /* A tab may navigate or close before the marker is handled. */ }
}

async function captureTab(tabId, eventType, options = {}) {
  try {
    const s = await api.storage.local.get(SETTINGS);
    if (!s.enabled) return skipped('paused', '监测已暂停，请先选择一种记录模式。');
    const tab = await api.tabs.get(tabId);
    if (!tab?.active || !tab?.url || tab.incognito) return skipped('inactive', '请在普通窗口打开当前活动网页后重试。');
    const win = await api.windows.get(tab.windowId);
    if (!win?.focused) return skipped('background', 'Firefox 当前在后台，请将网页窗口切到前台。');
    let url;
    try { url = new URL(tab.url); } catch (_) { return skipped('unsupported_page', '当前网页地址无法记录。'); }
    if (!['http:', 'https:'].includes(url.protocol)) return skipped('unsupported_page', '浏览器内部页面不记录，请打开普通 HTTP/HTTPS 网页。');
    const metadataOnly = metadataOnlySite(url);
    const mainBlocked = blockedSite(url, s.extraBlocked);
    const initialFocus = mainBlocked ? 'unverified' : await pageFocus(tabId, tab.url);
    if (eventType === 'page_interaction' && initialFocus !== 'focused') {
      return skipped('page_unfocused', '主网页已失去焦点，本次交互标记已取消。');
    }
    const browserName = BROWSERS.includes(s.browserLabel) ? s.browserLabel : await inferBrowser();
    const payload = {
      source:'browser_extension', client_version:CLIENT_VERSION, browser:browserName,
      event_type:eventType, event_at_utc:options.eventAtUtc || new Date().toISOString(),
      domain:url.hostname.toLowerCase(), path:metadataOnly ? '/' : url.pathname.slice(0,250),
      url:metadataOnly ? 'https://' + url.hostname.toLowerCase() + '/' : url.origin + url.pathname,
      page_title:tab.title || '', content_allowed:false,
      page_h1:'',meta_description:'',visible_text_excerpt:''
    };
    if (!mainBlocked && !metadataOnly && s.autoText && initialFocus === 'focused') {
      const granted = await api.permissions.contains({origins:['http://*/*', 'https://*/*']});
      if (granted) {
        try {
          const result = await api.scripting.executeScript({target:{tabId},func:extractVisibleText});
          if (result?.[0]?.result) {
            Object.assign(payload,result[0].result);
            payload.content_allowed = true;
          }
        } catch (_) { /* restricted pages, mid-navigation: metadata still useful */ }
      }
    }
    // Extraction/permissions calls can outlive a focus or navigation change.
    if (!await sameActivePage(tabId, tab.url)) return skipped('page_changed', '网页或焦点已变化，请重试。');
    let focus = mainBlocked ? 'unverified' : await pageFocus(tabId, tab.url);
    if (eventType === 'page_interaction' && focus !== 'focused') {
      return skipped('page_unfocused', '主网页已失去焦点，本次交互标记已取消。');
    }
    let service = null;
    if (focus !== 'focused') {
      service = await confirmedSidebar(s.extraBlocked);
      if (!await sameActivePage(tabId, tab.url)) return skipped('page_changed', '网页或焦点已变化，请重试。');
      // A sidebar sample may become stale while its local helper responds.
      if (!mainBlocked) focus = await pageFocus(tabId, tab.url);
    }
    if (mainBlocked && !service) return skipped('blocked', '该页面被排除，且未识别到已授权的侧栏活动。');
    if (service && focus !== 'focused') {
      sidebarMetadata(payload, service);
      focus = 'native_sidebar';
    } else if (focus !== 'focused') {
      payload.event_type = focus === 'unfocused' ? 'page_unfocused' : 'focus_unverified';
      payload.content_allowed = false;
      for (const field of ['page_h1', 'meta_description', 'visible_text_excerpt']) payload[field] = '';
      if (focus === 'unfocused') {
        for (const field of ['domain', 'path', 'url', 'page_title']) payload[field] = '';
      }
    } else if (['page_unfocused', 'page_focused', 'focus_unverified'].includes(eventType)) {
      payload.event_type = 'page_focused';
    }
    const fingerprint = JSON.stringify([focus,payload.event_type,payload.browser,payload.domain,payload.path,payload.url,
      payload.page_title,payload.page_h1,payload.meta_description,payload.visible_text_excerpt]);
    const last=recent.get(tabId);
    if (!['heartbeat', 'manual', 'page_interaction'].includes(eventType) && last &&
        last.fingerprint === fingerprint && Date.now()-last.time < 1400) return {ok:true, recorded:false, message:'刚刚已记录相同活动，已跳过重复事件。'};
    if (!(await api.storage.local.get(SETTINGS)).enabled) {
      return skipped('paused', '监测已暂停，本次活动未发送。');
    }
    if (eventType === 'page_interaction' && !freshInteractionTime(options.eventAtUtc)) {
      return skipped('stale_interaction', '交互标记已过期，本次活动未发送。');
    }
    const response = await fetch(ENDPOINT, {method:'POST',
      headers:{'Content-Type':'application/json','X-FocusBuddy-Source':'browser-extension-v1'},
      body:JSON.stringify(payload)});
    if (!response.ok) {
      console.warn('FocusBuddy receiver HTTP',response.status);
      return skipped('receiver_rejected', `接收器返回 HTTP ${response.status}，请查看 Python 终端。`);
    }
    const receipt = await response.json();
    if (receipt?.ok !== true || typeof receipt.saved !== 'boolean') {
      return skipped('invalid_acknowledgement', '接收器未确认记录是否保存，请检查当前 receiver.py 是否为新版。');
    }
    if (!receipt.saved) {
      if (receipt.reason === 'interaction_priority') {
        return {ok:true, recorded:false, saved:false, reason:'interaction_priority',
          message:'已跳过：实际侧栏/页面交互优先于自动焦点采样。'};
      }
      return {ok:true, recorded:false, saved:false, reason:'duplicate', message:'接收器已存在此活动，已跳过重复记录。'};
    }
    recent.set(tabId,{fingerprint,time:Date.now()});
    return {ok:true, recorded:true, saved:true, message:'已连接接收器并保存一条活动记录。'};
  } catch(err) {
    // Receiver may be offline; the extension must not interfere with browsing.
    console.warn('FocusBuddy: start Python receiver on localhost:8766',String(err));
    return skipped('capture_failed', '采集或连接失败，请确认 receiver.py 正在运行后重试。');
  }
}
async function captureCurrent(eventType) {
  try {
    const tabs=await api.tabs.query({active:true,lastFocusedWindow:true});
    if (tabs[0]?.id !== undefined) return await captureTab(tabs[0].id,eventType);
    return skipped('no_tab', '没有可采集的活动网页。');
  } catch(_) {return skipped('capture_failed', '无法读取当前网页，请重新加载扩展后重试。');}
}
api.tabs.onActivated.addListener(info=>{ void captureTab(info.tabId,'activated'); });
api.tabs.onUpdated.addListener((tabId,change,tab)=>{
  if(tab.active && ('url' in change || 'title' in change || change.status === 'complete'))
    void captureTab(tabId,'updated');
});
api.windows.onFocusChanged.addListener(windowId=>{
  if(windowId !== api.windows.WINDOW_ID_NONE) void captureCurrent('window_focused');
});
api.alarms.onAlarm.addListener(async alarm=>{
  if(alarm.name === ALARM_NAME) {
    await syncTrackingStatus();
    await captureCurrent('heartbeat');
  }
});
async function ensureAlarm() {
  const alarm = await api.alarms.get?.(ALARM_NAME);
  if (!alarm) await api.alarms.create(ALARM_NAME,{periodInMinutes:1});
}
async function refreshTracking(warmCapture = false) {
  try {await ensureAlarm();} catch (_) {console.warn('FocusBuddy Firefox heartbeat could not be restored.');}
  await syncTrackingStatus();
  if (warmCapture) setTimeout(() => {void captureCurrent('heartbeat');}, 0);
}
api.runtime.onInstalled.addListener(() => refreshTracking());
api.runtime.onStartup.addListener(() => refreshTracking());
api.storage.onChanged?.addListener((changes, areaName) => {
  if (areaName === 'local' && ['enabled', 'extraBlocked', 'autoText', 'browserLabel']
      .some(key => Object.prototype.hasOwnProperty.call(changes, key))) {
    void syncTrackingStatus();
  }
});
// Reloading the background context may not fire install/startup events. The
// stored enabled flag is always respected; warm-up never grants permission.
void refreshTracking(true);
api.runtime.onMessage.addListener((message, sender)=>{
  if(message?.type === 'focusbuddyPageInteraction') return capturePageInteraction(message, sender);
  if(message?.type === 'focusbuddyPageFocus') {
    if(sender?.id !== api.runtime.id || sender.frameId !== 0 ||
       !Number.isInteger(sender.tab?.id) || typeof message.focused !== 'boolean') return;
    void captureTab(sender.tab.id, message.focused ? 'page_focused' : 'page_unfocused');
    return;
  }
  if(message?.type==='captureNow') return syncTrackingStatus().then(() => captureCurrent('manual'));
});
