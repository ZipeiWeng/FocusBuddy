// A DOM id can expose window.browser as an HTML element in Chromium.
// Select the extension namespace by capabilities, never by its name alone.
const api = [globalThis.browser, globalThis.chrome].find(candidate =>
  typeof candidate?.runtime?.getManifest === 'function' &&
  typeof candidate?.storage?.local?.get === 'function');
const PATTERNS=['http://*/*','https://*/*'];
const $=id=>document.getElementById(id);
const note=$('message');
const DEFAULTS={enabled:false,autoText:false,browserLabel:'auto',extraBlocked:''};
const CLIENT_VERSION=api?.runtime?.getManifest?.()?.version || '3.2.2';
$('version').textContent='扩展版本：'+CLIENT_VERSION;
if(!api){
  $('status').textContent='扩展 API 不可用，请重新加载扩展后从浏览器工具栏打开。';
  note.textContent='未能连接浏览器扩展 API，采集尚未启动。';
  for(const id of ['capture','auto','metadata','pause','revoke','browserLabel','blocked']) $(id).disabled=true;
}
async function refresh(){
  if(!api) return;
  const s=await api.storage.local.get(DEFAULTS);
  let granted=false;
  try{granted=await api.permissions.contains({origins:PATTERNS});}catch(_){}
  $('status').textContent= !s.enabled ? '● 已暂停' :
    (s.autoText&&granted ? '● 正在自动记录当前标签页和文字' : '● 只记录标签页信息');
  $('browserLabel').value=s.browserLabel;
  $('blocked').value=s.extraBlocked;
  try { const res=await fetch('http://127.0.0.1:8766/health');
    $('receiver').textContent=res.ok?'电脑接收器：已连接':'电脑接收器：未连接';
  }catch(_){ $('receiver').textContent='电脑接收器：未连接（请运行 receiver.py）'; }
}
async function captureNow(prefix=''){
  note.textContent='正在检查当前标签页与本地接收器…';
  try{
    const result=await api.runtime.sendMessage({type:'captureNow'});
    if(!result || typeof result.message!=='string'){
      note.textContent='未收到采集结果，请在扩展管理页重新加载 FocusBuddy 后重试。当前弹窗版本：'+CLIENT_VERSION;
      return;
    }
    const versionNote=result.client_version!==CLIENT_VERSION
      ? '后台版本与弹窗不一致，请重新加载扩展。' : '';
    note.textContent=[prefix,result.message,versionNote].filter(Boolean).join('\n');
  }catch(_){note.textContent='扩展后台未响应，请在扩展管理页重新加载 FocusBuddy 后重试。';}
}
$('capture').addEventListener('click',()=>{void captureNow();});
$('auto').addEventListener('click',async()=>{
  note.textContent='请在浏览器弹出的权限窗口中确认。';
  try{
    const granted=await api.permissions.request({origins:PATTERNS});
    if(!granted){note.textContent='没有授权；可使用仅记录标题模式。';return;}
    await api.storage.local.set({enabled:true,autoText:true});
    await captureNow('已开启自动文字采集；已知 AI 聊天页面仍只记录标题和服务名称。');
  }catch(e){note.textContent='授权失败：'+String(e);}
  await refresh();
});
function clearFocusText(){
  // No current-tab lookup or activity row. Keep revocation independent of receiver availability.
  void fetch('http://127.0.0.1:8766/focus-content-reset',{
    method:'POST',keepalive:true,
    headers:{'Content-Type':'application/json','X-FocusBuddy-Source':'browser-extension-v1'},
    body:JSON.stringify({source:'browser_extension'})
  }).catch(()=>{});
}
$('metadata').addEventListener('click',async()=>{
  await api.storage.local.set({enabled:true,autoText:false});
  clearFocusText();
  await captureNow('已开启标题和网址记录。');await refresh();
});
$('pause').addEventListener('click',async()=>{
  await api.storage.local.set({enabled:false});
  clearFocusText();
  note.textContent='已暂停。';await refresh();
});
$('revoke').addEventListener('click',async()=>{
  await api.storage.local.set({autoText:false});
  clearFocusText();
  try{await api.permissions.remove({origins:PATTERNS});}catch(_){}
  note.textContent='已撤销广泛网页文字读取权限。';await refresh();
});
$('browserLabel').addEventListener('change',async()=>{
  await api.storage.local.set({browserLabel:$('browserLabel').value});
  await captureNow('已保存浏览器来源标签。');
});
$('blocked').addEventListener('change',async()=>{
  await api.storage.local.set({extraBlocked:$('blocked').value});
  note.textContent='已更新不采集的网站域名。';
});
refresh();
