"""Observe natural actions in a single loopback-only acceptance page."""

import focus_four_source_page as helper


PHASES = (
    ("work", 18, "FocusBuddy Work", "请阅读这段课程笔记，在空白处补一句你会写进报告的说明。"),
    ("sustained", 30, "FocusBuddy Distraction", "接下来换个话题。随意浏览下面的周末电影清单，也可以写下想看的片名。"),
    ("unknown", 12, "FocusBuddy Unclassified", "这是一条未分类的便签。随意浏览，不需要马上判断它属于哪项任务。"),
    ("recover", 14, "FocusBuddy Work", "回到课程笔记。再补一句说明你会怎样核对实际记录。"),
)

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FocusBuddy Ready</title>
<style>
body{margin:0;background:#edf2ee;color:#203228;font:18px system-ui,sans-serif}main{max-width:710px;margin:5vh auto;background:#fff;padding:28px 38px;border:1px solid #bfd0c3;border-radius:15px}h1{margin:.2em 0 .45em}button{font:inherit;background:#164a34;color:#fff;border:0;border-radius:9px;padding:14px 21px;cursor:pointer}#material{max-height:37vh;overflow:auto;line-height:1.65;padding-right:12px}textarea{box-sizing:border-box;width:100%;min-height:84px;font:inherit;border:1px solid #a8b7ab;border-radius:8px;padding:10px;margin-top:12px;color:inherit}details{border-bottom:1px solid #dde6df;padding:.5em 0}summary{cursor:pointer}details p{margin:.4em 0}.timer{font-variant-numeric:tabular-nums;color:#475e53}[hidden]{display:none!important}@media(max-width:700px){main{margin:4vh 12px;padding:24px}}
</style>
<main><h1>FocusBuddy 分心判断验收</h1><p id="prompt">准备好后点开始。接下来按页面提示自然地读、写或滚动即可。</p>
<section id="material"></section><textarea id="work-notes" hidden autocomplete="off" spellcheck="false" placeholder="在这里补一句报告笔记"></textarea>
<textarea id="leisure-notes" hidden autocomplete="off" spellcheck="false" placeholder="可选：记下想看的片名"></textarea>
<p id="remaining" class="timer"></p><button id="start">开始</button></main>
<script>
const start = document.querySelector('#start'), prompt = document.querySelector('#prompt');
const material = document.querySelector('#material'), workNotes = document.querySelector('#work-notes');
const leisureNotes = document.querySelector('#leisure-notes');
const remaining = document.querySelector('#remaining'), recentActivity = new Map();
const work = '<p>报告笔记：实验比较正在工作的时段与主动切换到无关活动的时段。采集时应同时标注阶段、可靠性和来源，避免把某一种传感器的观察直接当成真实行为。</p><p>当显示器或手机画面变化时，记录转换时间。数据缺失与没有活动需要用不同的状态表示。</p>';
const leisure = '<p>周末观影备选。点开你感兴趣的条目，或向下浏览。</p>' + [
 ['海边小镇','一班改道的火车，把三位陌生旅客留在有灯塔的海边小镇。'],
 ['深夜电台','一名主持人在节目结束后收到一封没有署名的来信。'],
 ['旧电影院','一家准备关门的老电影院决定在最后一晚放一部观众选出的电影。'],
 ['穿过森林','两位朋友徒步穿过森林，沿途记录山雀和远处的风声。'],
 ['橘子汽水','主人公回到小时候生活的街区，发现一家小店仍记得他的口味。'],
 ['周日合唱','合唱团给附近的公园排演节目，到了周末却突然下起雨。'],
 ['沿河骑车','一张旧地图把朋友们带到一支沿河演出的乐队面前。'],
 ['借来的房子','两个旅人互换房间，各自在书架上找到一张留下来的纸条。'],
 ['星光邮差','一个骑自行车的邮差，夜里为整座山城送出旧年的最后一封信。'],
 ['房顶的夏天','夏夜里，邻居们把各家最喜欢的唱片带到了公共楼顶。'],
 ['海港烟花','节日当天，一位摄影师本来只想拍下日落，最后留在了港口。'],
 ['雨中的面包店','雨天，一群客人被困在面包店，店主试做一种新的甜点。'],
].map(([name,desc]) => '<details><summary>'+name+'</summary><p>'+desc+'</p></details>').join('');
let phase = '', title = 'FocusBuddy Ready', shownAt = 0, polling = false;
async function post(path, body, extra={}) {
  const response = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body), ...extra});
  if (!response.ok) throw Error('请求失败');
  return await response.json();
}
function foreground() {return document.visibilityState === 'visible' && document.hasFocus();}
function refreshTitle() {
  if (!phase || !foreground()) return;
  const next = title + ' | ' + Math.floor((performance.now() - shownAt) / 5000);
  if (document.title !== next) document.title = next;
}
function track(kind) {
  if (!foreground() || !phase || phase === 'done') return;
  const now = performance.now();
  if (now - (recentActivity.get(kind) ?? -Infinity) < 900) return;
  recentActivity.set(kind, now);
  void post('/event', {kind:'activity', phase, activity:kind}, {keepalive:true}).catch(() => {});
}
for (const editor of [workNotes, leisureNotes]) {
  editor.addEventListener('input', event => {if (event.isTrusted) track('input');});
}
material.addEventListener('scroll', event => {if (event.isTrusted) track('scroll');}, {passive:true});
material.addEventListener('click', event => {if (event.isTrusted && event.target.closest('summary')) track('open_item');});
async function update() {
  if (polling) return;
  polling = true;
  try {
    const state = await (await fetch('/state', {cache:'no-store'})).json();
    if (!state.started) return;
    start.hidden = true;
    if (state.phase !== phase) {
      phase = state.phase; title = state.title; shownAt = performance.now(); recentActivity.clear();
      prompt.textContent = state.prompt;
      material.innerHTML = phase === 'sustained' ? leisure : phase === 'unknown' ?
        '<p>便签：星期三之前归还一本书。蓝色封皮，夹了一张明信片。</p>' : state.done ? '' : work;
      workNotes.hidden = !['work','recover'].includes(phase);
      leisureNotes.hidden = phase !== 'sustained';
      refreshTitle();
      await post('/event', {kind:'shown', phase});
    } else refreshTitle();
    remaining.textContent = state.done ? '' : `本阶段剩余 ${state.remaining} 秒`;
  } catch (_) {
    remaining.textContent = '接收器连接中断，请告知助理。';
  } finally { polling = false; }
}
start.onclick = async () => {
  start.disabled = true;
  try { await post('/start', {}); await update(); }
  catch (_) { prompt.textContent = '开始失败，请告知助理。'; start.disabled = false; }
};
update(); setInterval(update, 400);
</script></html>""".encode("utf-8")


class NaturalSession(helper.Session):
    def event(self, payload):
        if payload.get("kind") != "activity":
            super().event(payload)
            return
        state = self.state()
        phase, activity = payload.get("phase"), payload.get("activity")
        if (state.get("started") and not state.get("done") and phase == state.get("phase")
                and activity in ("input", "scroll", "open_item")):
            self.log("participant_activity", phase=phase, activity=activity)


if __name__ == "__main__":
    helper.PHASES = PHASES
    helper.PAGE = PAGE
    helper.Session = NaturalSession
    helper.main()
