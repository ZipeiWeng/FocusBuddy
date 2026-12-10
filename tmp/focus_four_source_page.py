"""One controlled, local-only FocusBuddy participant session."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from time import monotonic


PHASES = (
    ("work", 20, "FocusBuddy Work", "工作：校对报告。每隔约 3 秒点一下下面的核对按钮。"),
    ("brief", 7, "FocusBuddy Distraction", "短暂切换：看一下非任务内容，继续点按钮。"),
    ("reset", 10, "FocusBuddy Work", "回到报告：继续校对并点按钮。"),
    ("sustained", 27, "FocusBuddy Distraction", "持续切换：暂时放下报告，只看非任务内容。继续每约 3 秒点一次按钮。"),
    ("unknown", 12, "FocusBuddy Unclassified", "打开一段未分类内容。继续点按钮，系统应保留判断。"),
    ("recover", 17, "FocusBuddy Work", "回到报告：继续校对并点按钮。"),
)

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FocusBuddy Ready</title>
<style>body{background:#eef2ee;color:#203228;font:18px system-ui,sans-serif;margin:0}main{max-width:680px;margin:9vh auto;background:white;padding:38px;border:1px solid #c0d7cb;border-radius:18px}h1{margin:0 0 20px}button{font:inherit;background:#184b35;color:white;border:0;border-radius:10px;padding:15px 24px;cursor:pointer}button[hidden]{display:none}#remain{font-variant-numeric:tabular-nums;color:#405c4d}#material{min-height:2.8em;color:#405c4d}@media(max-width:710px){main{margin:5vh 14px;padding:24px}}</style>
<main><h1>FocusBuddy 分心判断验收</h1><p id="prompt">等采集就绪后再点开始。手机 App 采集由助理单独确认。</p>
<p id="material"></p><p id="remain" aria-live="polite"></p>
<button id="start">开始</button><button id="action" hidden>已查看，继续</button></main>
<script>
let phase = '', count = 0, polling = false, started = false;
const start = document.querySelector('#start'), action = document.querySelector('#action');
const prompt = document.querySelector('#prompt'), remaining = document.querySelector('#remain');
const material = document.querySelector('#material');
const notes = {work:'核对：距离以米记录，时间以 UTC 记录。确认单位和时区一致。', reset:'核对：把采样日期与文件标题对照。', recover:'核对：区分真实记录、模拟事件和推断结果。', brief:'休闲内容：周末在城市里散步，路边的咖啡店开了一扇窗。', sustained:'休闲内容：周末电影和城市散步清单。继续查看与当前报告无关的内容。', unknown:'临时便签：这行文本的用途没有在本次任务配置中标注。'};
async function post(path, body) {
  const response = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  if (!response.ok) throw Error('请求失败');
  return await response.json();
}
async function update() {
  if (polling) return;
  polling = true;
  try {
    const state = await (await fetch('/state', {cache:'no-store'})).json();
    if (!state.started) return;
    started = true; start.hidden = true;
    if (state.phase !== phase) {
      phase = state.phase; count = 0;
      document.title = state.title + ' | 0';
      prompt.textContent = state.prompt;
      material.textContent = notes[phase] || '';
      action.hidden = state.done;
      await post('/event', {kind:'shown', phase});
    }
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
action.onclick = async () => {
  if (!started || !phase || phase === 'done') return;
  const clickedPhase = phase;
  const prefix = document.title.split(' | ')[0];
  document.title = prefix + ' | ' + (++count);
  try { await post('/event', {kind:'clicked', phase:clickedPhase, count}); }
  catch (_) { remaining.textContent = '点击记录失败，请告知助理。'; }
};
update(); setInterval(update, 400);
</script></html>""".encode("utf-8")


class Session:
    def __init__(self, output):
        output.mkdir(parents=True, exist_ok=True)
        self.stream = (output / "participant_actions.jsonl").open("x", encoding="utf-8")
        self.outputs = output
        self.t0 = None
        self.utc0 = None
        self.done_at = None
        self.last_shown = None

    def log(self, kind, **fields):
        stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        self.stream.write(json.dumps({"event": kind, "timestamp_utc": stamp, **fields}, ensure_ascii=False) + "\n")
        self.stream.flush()

    def start(self):
        if self.t0 is not None:
            return self.state()
        self.t0 = monotonic()
        self.utc0 = datetime.now(timezone.utc)
        schedule = []
        start = self.utc0
        for name, duration, title, prompt in PHASES:
            end = start + timedelta(seconds=duration)
            schedule.append({"phase": name, "title": title, "prompt": prompt,
                             "scheduled_start_utc": start.isoformat(timespec="milliseconds"),
                             "scheduled_end_utc": end.isoformat(timespec="milliseconds")})
            start = end
        with (self.outputs / "participant_schedule.json").open("x", encoding="utf-8") as stream:
            json.dump({"phase_schedule": schedule, "time_source": "local_server_monotonic_and_utc",
                       "phone_precheck": "independent_of_browser_stages"}, stream, ensure_ascii=False, indent=2)
        self.log("started", start_utc=self.utc0.isoformat(timespec="milliseconds"))
        print("PARTICIPANT_STARTED " + self.utc0.isoformat(timespec="milliseconds"), flush=True)
        return self.state()

    def state(self):
        if self.t0 is None:
            return {"started": False}
        elapsed = monotonic() - self.t0
        for name, duration, title, prompt in PHASES:
            if elapsed < duration:
                return {"started": True, "done": False, "phase": name, "title": title, "prompt": prompt,
                        "remaining": int(duration - elapsed + .999)}
            elapsed -= duration
        if self.done_at is None:
            self.done_at = monotonic()
            self.log("scheduled_session_ended_observed")
            print("PARTICIPANT_FINISHED " + datetime.now(timezone.utc).isoformat(timespec="milliseconds"), flush=True)
        return {"started": True, "done": True, "phase": "done", "title": "FocusBuddy Finished",
                "prompt": "动作已完成，可以回到助理对话。"}

    def event(self, payload):
        state = self.state()
        if not state.get("started"):
            return
        phase = payload.get("phase")
        kind = payload.get("kind")
        if kind == "shown" and phase == state["phase"] and phase != self.last_shown:
            if self.last_shown is not None:
                self.log("phase_ended_in_preview", phase=self.last_shown)
            self.log("phase_shown", phase=phase, prompt=state["prompt"])
            self.last_shown = phase
        if kind == "clicked" and phase == state["phase"] and not state["done"]:
            count = payload.get("count")
            if type(count) is int and 1 <= count <= 1000:
                self.log("participant_clicked", phase=phase, count=count)


class Handler(BaseHTTPRequestHandler):
    def send_body(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def json(self, value, status=200):
        self.send_body(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path == "/":
            self.send_body(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/state":
            self.json(self.server.session.state())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path not in ("/start", "/event"):
            self.send_error(404)
            return
        if self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}":
            self.send_error(403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 512:
                raise ValueError("invalid payload length")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("invalid payload")
        except (ValueError, UnicodeError):
            self.json({"error": "invalid_payload"}, 400)
            return
        if self.path == "/start":
            self.json(self.server.session.start())
        else:
            self.server.session.event(payload)
            self.json({"ok": True})

    def log_message(self, *_args):
        pass


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-wait", type=int, default=210)
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", 8767), Handler) as server:
        session = server.session = Session(args.output)
        server.timeout = .4
        ready = monotonic()
        print("PARTICIPANT_PAGE_READY http://127.0.0.1:8767/", flush=True)
        try:
            while True:
                if session.t0 is None and monotonic() - ready >= args.max_wait:
                    session.log("not_started")
                    break
                if session.done_at is not None and monotonic() - session.done_at >= 20:
                    break
                server.handle_request()
                session.state()
        finally:
            session.stream.close()


if __name__ == "__main__":
    main()
