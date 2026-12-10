// FocusBuddy Browser Sensor 3.2 (multi-browser, local-only)
// The user must opt in via popup; only the active, focused tab is recorded.
const api = typeof browser !== 'undefined' ? browser : chrome;
const ENDPOINT = 'http://127.0.0.1:8766/event';
const ALARM_NAME = 'focusbuddy_browser_heartbeat';
const HEARTBEAT_MS = 4800;
const HEARTBEAT_RECENT_MS = 4400;
// Only the latest foreground observation is eligible for de-duplication.
// Holding one entry avoids retaining excerpts for every tab ever opened.
let recent = null;
const CLIENT_VERSION = (() => {
  try {return api.runtime.getManifest?.()?.version || '3.2.2';}
  catch (_) {return '3.2.2';}
})();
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
const AI_METADATA_HOSTS = ['chatgpt.com', 'chat.openai.com', 'claude.ai', 'gemini.google.com',
  'copilot.microsoft.com', 'chat.mistral.ai'];
const SKIP_PARTS = ['bank', 'payment', 'checkout', 'signin', 'password', 'wallet', 'billing', 'oauth', 'authenticate'];
const BROWSERS = ['chrome', 'edge', 'brave', 'opera', 'vivaldi', 'firefox', 'safari', 'chromium', 'other'];
const SETTINGS = {enabled:false, autoText:false, browserLabel:'auto', extraBlocked:''};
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
  return AI_METADATA_HOSTS.includes(url.hostname.toLowerCase().replace(/\.+$/, ''));
}
function blockedSite(url, custom) {
  const host = url.hostname.toLowerCase().replace(/\.+$/, '');
  const path = url.pathname.toLowerCase();
  const extras = String(custom || '').toLowerCase().split(/[\s,;]+/).filter(Boolean);
  // Exact AI chat hosts may emit title/base-URL metadata. Their unknown
  // subdomains remain blocked, and a custom exclusion always wins.
  const defaultBlocked = SKIP_HOSTS.some(x => (host === x || host.endsWith('.' + x)) &&
    !(host === x && AI_METADATA_HOSTS.includes(x)));
  if (defaultBlocked || AI_METADATA_HOSTS.some(x => host.endsWith('.' + x)) ||
      extras.some(x => host === x || host.endsWith('.' + x)) ||
      SKIP_PARTS.some(x => host.includes(x) || path.includes(x))) return true;
  if (metadataOnlySite(url)) {
    let decodedPath;
    try {decodedPath = decodeURIComponent(path);} catch (_) {return true;}
    return /(?:^|\/)(?:auth|login|log-in|signin|sign-in|signup|sign-up|account|accounts|register|registration)(?:[\/.;]|$)/i.test(decodedPath);
  }
  return false;
}
// Match the local receiver's private-page exclusions before injecting a
// text reader. The receiver independently checks every submitted excerpt.
function mayReadText(url) {
  const host = url.hostname.toLowerCase().replace(/\.+$/, '');
  if (url.username || url.password || !host.includes('.') ||
      /\.(local|internal|localhost|\d+)$/.test(host)) return false;
  let path;
  try {path = decodeURIComponent(url.pathname);} catch (_) {return false;}
  return !/(?:sign-?in|(?:^|[./_-])(?:auth|log-?in|sign-?up|accounts?|register|registration|inbox|mail|webmail)(?:[./_;-]|$))/i.test(host + path)
    && !SKIP_PARTS.some(part => path.toLowerCase().includes(part));
}
// Executed only within the currently focused tab, after explicit user permission.
function extractVisibleText(expectedUrl) {
  if (location.href !== expectedUrl || document.visibilityState !== 'visible') return null;
  function clean(s, n) {return String(s || '').replace(/\s+/g,' ').trim().slice(0,n);}
  const excluded = 'script,style,noscript,textarea,button,input,select,option,form,[contenteditable],[role="textbox"],[aria-hidden="true"]';
  const h1 = clean([...document.querySelectorAll('h1')].slice(0,2)
    .filter(x => !x.closest(excluded) && !x.querySelector(excluded))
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
        if (el.closest(excluded)) return NodeFilter.FILTER_REJECT;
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
function captureResult(ok, saved, reason, message) {
  return {ok, saved, reason, message, client_version: CLIENT_VERSION};
}

async function captureTab(tabId, eventType) {
  try {
    const s = await api.storage.local.get(SETTINGS);
    if (!s.enabled) return captureResult(false, false, 'paused', '当前浏览器的监测已暂停，请先选择一种记录模式。');
    let tab;
    try {tab = await api.tabs.get(tabId);} catch (_) {
      return captureResult(false, false, 'no_tab', '当前标签页已关闭，请打开普通网页后重试。');
    }
    if (!tab) return captureResult(false, false, 'no_tab', '没有找到当前标签页。');
    if (tab.incognito) return captureResult(false, false, 'incognito', '无痕标签页不记录，请使用普通窗口。');
    if (!tab.active) return captureResult(false, false, 'inactive', '标签页不是当前活动页，未记录。');
    if (!tab.url) return captureResult(false, false, 'internal', '当前页面没有可记录的网址，请打开普通网页。');
    const win = await api.windows.get(tab.windowId);
    if (!win?.focused) return captureResult(false, false, 'background', '浏览器窗口不在前台，请切换到要记录的网页。');
    let url;
    try {url = new URL(tab.url);} catch (_) {
      return captureResult(false, false, 'internal', '当前网址无法识别，请打开普通网页。');
    }
    if (!['http:', 'https:'].includes(url.protocol)) {
      return captureResult(false, false, 'internal', '浏览器设置页、扩展页等内部页面不记录，请切换到普通网页。');
    }
    if (blockedSite(url, s.extraBlocked)) {
      return captureResult(false, false, 'blocked', '当前网站或登录/账户页面被隐私规则或自定义排除规则跳过。');
    }
    const privateService = metadataOnlySite(url);
    const heartbeat = eventType === 'heartbeat';
    const browserName = BROWSERS.includes(s.browserLabel) ? s.browserLabel : await inferBrowser();
    const payload = {
      source:'browser_extension', client_version:CLIENT_VERSION, browser:browserName,
      event_type:eventType, event_at_utc:new Date().toISOString(),
      domain:url.hostname.toLowerCase(), path:privateService ? '/' : url.pathname.slice(0,250),
      url:privateService ? 'https://' + url.hostname.toLowerCase() + '/' : url.origin + url.pathname,
      page_title:tab.title || '', content_allowed:false,
      page_h1:'',meta_description:'',visible_text_excerpt:''
    };
    if (s.autoText && !privateService && !heartbeat && mayReadText(url)) {
      const granted = await api.permissions.contains({origins:['http://*/*', 'https://*/*']});
      if (granted) {
        try {
          const result = await api.scripting.executeScript({target:{tabId},func:extractVisibleText,args:[tab.url]});
          if (result?.[0]?.result) {
            Object.assign(payload,result[0].result);
            payload.content_allowed = true;
          }
        } catch (_) { /* restricted pages, mid-navigation: metadata still useful */ }
      }
    }
    // Popup settings, foreground window and navigation may change while awaited
    // browser APIs are running. Do not send a stale or newly paused capture.
    const currentSettings = await api.storage.local.get(SETTINGS);
    if (!currentSettings.enabled) return captureResult(false, false, 'paused', '监测已暂停，本次待发送记录已取消。');
    if (blockedSite(url, currentSettings.extraBlocked)) {
      return captureResult(false, false, 'blocked', '网站已加入排除规则，本次记录已取消。');
    }
    const currentTab = await api.tabs.get(tabId);
    if (!currentTab?.active || currentTab.url !== tab.url || currentTab.incognito ||
        (!heartbeat && currentTab.title !== tab.title)) {
      return captureResult(false, false, 'inactive', '标签页已切换或导航，请在当前网页重新采集。');
    }
    if (!(await api.windows.get(currentTab.windowId))?.focused) {
      return captureResult(false, false, 'background', '浏览器窗口已离开前台，本次记录已取消。');
    }
    if (!currentSettings.autoText) {
      payload.content_allowed = false;
      for (const field of ['page_h1','meta_description','visible_text_excerpt']) payload[field] = '';
    }
    if (heartbeat) payload.page_title = currentTab.title || '';
    const metadataFingerprint = JSON.stringify([payload.browser,payload.domain,payload.path,payload.url,payload.page_title]);
    const fingerprint = JSON.stringify([metadataFingerprint,payload.page_h1,payload.meta_description,payload.visible_text_excerpt]);
    const last = recent?.tabId === tabId ? recent : null;
    // A -> B -> A and regaining window focus are real changes. Even when
    // the title matches, the receiver needs them to replace the previous tab.
    if (last && (heartbeat
      ? last.metadataFingerprint === metadataFingerprint && Date.now()-last.metadataTime < HEARTBEAT_RECENT_MS
      : eventType === 'updated' && last.fingerprint === fingerprint && Date.now()-last.time < 1400)) {
      return captureResult(true, false, 'duplicate', '刚刚已记录相同内容，已跳过重复事件。');
    }
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);
    try {
      const response = await fetch(ENDPOINT, {method:'POST',
        headers:{'Content-Type':'application/json','X-FocusBuddy-Source':'browser-extension-v1'},
        body:JSON.stringify(payload), signal:controller.signal});
      if (!response.ok) {
        const detail = response.status === 409 ? 'CSV 表头需要迁移，请查看 Python 终端。' :
          response.status === 500 ? '写入 CSV 失败，请检查 Python 终端及文件是否被占用。' : '请查看 Python 终端。';
        return captureResult(false, false, 'receiverfailed', `接收器返回 HTTP ${response.status}；${detail}`);
      }
      const receipt = await response.json();
      if (receipt?.ok !== true) {
        return captureResult(false, false, 'receiverfailed', '接收器没有确认写入成功，请检查当前 receiver.py 是否为新版。');
      }
      const received = Date.now();
      recent = {tabId, ...(heartbeat ? {} : {fingerprint,time:received}),
        metadataFingerprint, metadataTime:received};
      if (receipt.saved === false) return captureResult(true, false, 'duplicate', '接收器已存在此事件，已跳过重复记录。');
      return captureResult(true, true, 'recorded', privateService
        ? '已写入 AI 标签页标题和服务名称；不采集聊天正文或会话 URL。'
        : '已连接接收器，并成功写入一条 CSV 记录。');
    } catch (err) {
      if (controller.signal.aborted || err?.name === 'AbortError') {
        return captureResult(false, false, 'timeout', '连接接收器超过 5 秒，请确认 receiver.py 正在运行后重试。');
      }
      return captureResult(false, false, 'receiverfailed', '无法连接或读取接收器响应，请运行 receiver.py 并保持终端打开。');
    } finally {clearTimeout(timeout);}
  } catch(err) {
    // Receiver may be offline; the extension must not interfere with browsing.
    console.warn('FocusBuddy: start Python receiver on localhost:8766',String(err));
    return captureResult(false, false, 'receiverfailed', '采集未完成，请重新加载扩展并检查 Python 接收器。');
  }
}
async function captureCurrent(eventType) {
  try {
    if (!(await api.storage.local.get(SETTINGS)).enabled) {
      return captureResult(false, false, 'paused', '当前浏览器的监测已暂停，请先选择一种记录模式。');
    }
    const tabs=await api.tabs.query({active:true,lastFocusedWindow:true});
    if (tabs[0]?.id !== undefined) return captureTab(tabs[0].id,eventType);
    return captureResult(false, false, 'no_tab', '没有找到当前标签页，请打开普通网页后重试。');
  } catch(_) {
    return captureResult(false, false, 'no_tab', '无法读取当前标签页，请重新加载扩展后重试。');
  }
}
let heartbeatTimer = null;
let heartbeatInFlight = null;
let heartbeatGeneration = 0;

function cancelHeartbeatTimer() {
  if (heartbeatTimer !== null) clearTimeout(heartbeatTimer);
  heartbeatTimer = null;
}
function stopFastHeartbeat() {
  heartbeatGeneration++;
  recent = null;
  cancelHeartbeatTimer();
}
function scheduleFastHeartbeat(canRetry = true) {
  if (heartbeatTimer === null) {
    heartbeatTimer = setTimeout(() => {
      heartbeatTimer = null;
      void refreshHeartbeat(canRetry);
    }, HEARTBEAT_MS);
  }
}
function maintainFastHeartbeat(capture, canRetry = true) {
  const generation = heartbeatGeneration;
  return capture.then(result => {
    if (generation !== heartbeatGeneration) return result;
    if (['recorded','duplicate','receiverfailed','timeout'].includes(result.reason)) {
      scheduleFastHeartbeat();
    } else if (canRetry && ['no_tab','inactive'].includes(result.reason)) {
      // During a tab switch Chrome may briefly have no active tab. Re-check
      // focus and permissions once before falling back to the recovery alarm.
      scheduleFastHeartbeat(false);
    }
    return result;
  });
}
function refreshHeartbeat(canRetry = true) {
  if (heartbeatInFlight) return heartbeatInFlight;
  cancelHeartbeatTimer();
  heartbeatInFlight = maintainFastHeartbeat(captureCurrent('heartbeat'), canRetry).finally(() => {heartbeatInFlight = null;});
  return heartbeatInFlight;
}

api.tabs.onActivated.addListener(info=>{ void maintainFastHeartbeat(captureTab(info.tabId,'activated')); });
api.tabs.onUpdated.addListener((tabId,change,tab)=>{
  if(tab.active && ('url' in change || 'title' in change || change.status === 'complete'))
    void maintainFastHeartbeat(captureTab(tabId,'updated'));
});
api.tabs.onRemoved?.addListener(tabId=>{if (recent?.tabId === tabId) recent = null;});
api.windows.onFocusChanged.addListener(windowId=>{
  stopFastHeartbeat();
  if (windowId === api.windows.WINDOW_ID_NONE) return;
  const generation = heartbeatGeneration;
  void maintainFastHeartbeat(captureCurrent('window_focused')).then(result => {
    // Chrome can announce focus before windows.get reports it. Retry once
    // with all normal checks, then leave background windows alone.
    if (result.reason === 'background' && generation === heartbeatGeneration && heartbeatTimer === null) {
      heartbeatTimer = setTimeout(() => {
        heartbeatTimer = null;
        void maintainFastHeartbeat(captureCurrent('window_focused'), false);
      }, 250);
    }
  });
});
api.storage.onChanged?.addListener((changes, area) => {
  if (area !== 'local') return;
  if (changes.autoText || changes.extraBlocked) recent = null;
  if (changes.enabled && changes.enabled.newValue !== true) stopFastHeartbeat();
  else if (changes.enabled || changes.extraBlocked) scheduleFastHeartbeat();
});
api.alarms.onAlarm.addListener(alarm=>{
  if(alarm.name === ALARM_NAME) void refreshHeartbeat();
});
let alarmCheck;
function ensureAlarm() {
  if (!alarmCheck) {
    alarmCheck = (async () => {
      if (!await api.alarms.get(ALARM_NAME)) await api.alarms.create(ALARM_NAME,{periodInMinutes:1});
    })().finally(() => {alarmCheck = null;});
  }
  return alarmCheck;
}
let initialization;
function initializeWorker() {
  if (!initialization) initialization = (async () => {
    try {await ensureAlarm();} catch (err) {console.warn('FocusBuddy heartbeat setup:',String(err));}
    // Browser settings remain opt-in. Reloading an enabled extension samples
    // its current tab once; paused installs make no page or network request.
    return refreshHeartbeat();
  })();
  return initialization;
}
api.runtime.onInstalled.addListener(initializeWorker);
api.runtime.onStartup.addListener(initializeWorker);
api.runtime.onMessage.addListener((message, sender, sendResponse)=>{
  if(message?.type !== 'captureNow') return;
  if(sender?.id !== api.runtime.id || sender.url !== api.runtime.getURL('popup.html')) {
    sendResponse(captureResult(false, false, 'blocked', '扩展请求来源无效，未采集。'));
    return false;
  }
  void maintainFastHeartbeat(captureCurrent('manual')).then(sendResponse, () => {
    sendResponse(captureResult(false, false, 'receiverfailed', '采集失败，请重新加载扩展后重试。'));
  });
  return true;
});
const workerReady = initializeWorker();
