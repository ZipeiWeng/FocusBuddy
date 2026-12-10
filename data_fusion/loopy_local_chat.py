"""Short, contextual replies from Loopy's optional on-device Qwen model."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import time
import unicodedata

# b8123's stdin is one user message. Render bounded history as real Qwen3
# messages instead of asking the model to interpret a pasted transcript.
# This template and system prompt must be ASCII on the Windows CLI. Speech,
# including Chinese, only enters via UTF-8 stdin. No prompt file is required.
_CHAT_TEMPLATE = (
    r"{% for msg in messages %}{% if msg['role'] == 'system' %}"
    r"{{ '<|im_start|>system\n' + msg['content'] + '<|im_end|>\n' }}"
    r"{% else %}{% for turn in msg['content'].split('@@!') %}"
    r"{% set pair = turn.split('@@M@@') %}"
    r"{{ '<|im_start|>' + pair[0] + '\n' + pair[1] + '<|im_end|>\n' }}"
    r"{% endfor %}{% endif %}{% endfor %}"
    r"{% if add_generation_prompt %}{{ '<|im_start|>assistant\n<think>\n\n</think>\n\n' }}{% endif %}"
)
_SYSTEM = ("You are Loopy, a friendly little desk robot, chatting aloud with the user. "
           "Respond to the newest message in context, naturally and briefly. "
           "When recalling facts about the speaker, address them as you, never I. "
           "Do not sacrifice factual accuracy to brevity. "
           "You can chat, help with focus sessions and set alarms and timers via voice controls. "
           "Never invent what you or the user are doing. Never claim an action succeeded. "
           "Only the controller handles real actions. If a request lacks a detail, ask for it. "
           "No lists, stage directions, repeated lines, or unsolicited greetings.")


def _line(value: str) -> str:
    # One stdin line per turn. Don't let a transcript insert ChatML control tokens.
    value = re.sub(r"/(?:no_)?think\b", "", value, flags=re.I)
    return " ".join(re.sub(r"\x00|<\||\|>|@@!|@@M@@", " ", value).split())


def _key(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def _unfounded(text):
    # This component has no access to the user's files or to the actuator.
    # A made-up status in the tiny model's history easily takes over later turns.
    return bool(re.search(
        r"我(?:现在|这会儿)?(?:正在|在|忙着)(?:帮你|为你)?(?:整理|收集|搜集|查找|准备)(?:你的|一些)?(?:资料|文件|文档|数据)"
        r"|我(?:已经|已|刚刚)(?:帮你|为你)?(?:设置|设好|启动|取消|开启|关闭)(?:了)?(?:闹钟|计时|提醒|专注)"
        r"|i(?:'m| am) (?:organising|organizing|sorting|gathering) (?:your |the )?(?:files|documents|materials)"
        r"|i(?:'ve| have)? (?:set|started|cancelled|canceled) (?:a |an |the |your )?(?:timer|alarm|reminder)",
        text.replace("’", "'"), re.I))


def _recent(history):
    recent = []
    for item in (history or [])[-4:]:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            continue
        content = item.get("content")
        if not isinstance(content, str) or not (content := _line(content)):
            continue
        if item["role"] == "assistant" and _unfounded(content):
            if recent and recent[-1]["role"] == "user":
                recent.pop()
            continue
        recent.append({"role": item["role"], "content": content[:120]})
    return recent


def _prompt(utterance, zh, history):
    parts = [f"{m['role']}@@M@@{m['content']}" for m in history]
    instruction = "用一两句中文直接回答。" if zh else "Reply briefly in British English."
    parts.append(f"user@@M@@{utterance[:300]} {instruction} /no_think\n")
    return "@@!".join(parts).encode("utf-8")


def chat_messages(utterance, language, history):
    """Same roles and bounds for an already-running local model server."""
    instruction = "口语中文，通常一句话，尽量在30字内。" if language == "zh-CN" else "Use one short British English sentence."
    return [{"role": "system", "content": _SYSTEM}, *_recent(history),
            {"role": "user", "content": f"{_line(utterance)[:300]} {instruction} /no_think"}]


def validate_reply(text, utterance, language, history):
    """Drop fabricated status, speaker echoes, and answers copied into new turns."""
    if not isinstance(text, str) or not text.strip():
        return ""
    zh = language == "zh-CN"
    answer = _answer((text + " [end of text]").encode(), zh)
    key = _key(answer)
    if not key or key == _key(utterance) or _unfounded(answer):
        return ""
    if _key(utterance) not in {"再说一遍", "重复一遍", "saythatagain", "repeatthat"}:
        for prior in _recent(history):
            if prior["role"] == "assistant":
                old = _key(prior["content"])
                if len(old) >= (7 if zh else 15) and key.startswith(old):
                    return ""
    return answer


def _answer(raw, zh):
    # b8123 writes the interactive prompt and an empty reasoning block to stdout.
    text = raw.decode("utf-8", errors="ignore").strip().removeprefix(">").strip()
    text = re.sub(r"^<think>.*?</think>", "", text, count=1, flags=re.S).strip()
    text, end, _ = text.partition("[end of text]")
    if any(token in text for token in ("<think", "</think", "<|", "/no_think")):
        return ""
    # The local speech engines can read a pictograph as a string of symbols.
    text = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]", "", text)
    text = re.sub(r"^\s*(?:Loopy|助手|assistant)\s*[:：]\s*", "", text, flags=re.I)
    text = re.split(r"(?:^|\s|\|)(?:用户|User|Loopy|助手|assistant)\s*[:：]", text, maxsplit=1, flags=re.I)[0]
    text = " ".join(text.replace("**", "").split())
    if not text or bool(re.search(r"[\u3400-\u9fff]", text)) != zh:
        return ""
    # Never send a cut-off thought or a truncated last sentence to the speaker.
    limit = 70 if zh else 160
    if not end or len(text) > limit:
        boundary = max(text.rfind(mark, 0, limit) for mark in "。！？.!?")
        text = text[:boundary + 1]
    return text


class LocalChat:
    """Run the bundled CPU CLI on demand, without a server or prompt files."""

    def __init__(self, model_path, *, timeout=None):
        self.model = Path(model_path)
        self.executable = self.model.parent / "llama-b8123" / "llama-completion.exe"
        if timeout is None:
            timeout = 20.0 if "qwen3-4b" in self.model.name.lower() else 7.0
        self.timeout = timeout

    def __call__(self, utterance, language, history):
        if not isinstance(utterance, str) or not (utterance := _line(utterance)):
            return ""
        zh = language == "zh-CN"
        history = _recent(history)
        if _key(utterance) in {"再说一遍", "重复一遍", "saythatagain", "repeatthat"}:
            prior = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), "")
            if prior and bool(re.search(r"[\u3400-\u9fff]", prior)) == zh:
                return prior
        context = history
        try:
            if not self.model.is_file() or not self.executable.is_file():
                return ""
            command = [
                str(self.executable), "-m", str(self.model), "--conversation", "--single-turn",
                "--simple-io", "--no-display-prompt", "--color", "off", "--no-escape",
                # Fixed CPU-only settings make automatic GPU memory fitting unnecessary.
                "--reasoning-budget", "0", "--no-warmup", "--device", "none", "-ngl", "0", "--fit", "off",
                "-t", "4", "-c", "2048", "-n", "72", "--temp", "0.5",
                "--repeat-penalty", "1.08", "--repeat-last-n", "96",
                "--jinja", "--chat-template", _CHAT_TEMPLATE,
                "--system-prompt", _SYSTEM,
            ]
            # Exclude inherited API credentials, model download, cache and log settings.
            env = {k: v for k, v in os.environ.items()
                   if k.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH", "NUMBER_OF_PROCESSORS"}}
            deadline = time.monotonic() + self.timeout
            timeout = self.timeout
            # If a new question just produces the preceding reply, retry once without
            # the model's own words. Both calls share the original timeout.
            for attempt in range(2):
                result = subprocess.run(
                    command, input=_prompt(utterance, zh, context),
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                    timeout=timeout, check=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                answer = _answer(result.stdout, zh)
                if not answer:
                    return ""
                if validate_reply(answer, utterance, language, history):
                    return answer
                timeout = deadline - time.monotonic()
                if attempt or timeout < 1.5:
                    break
                context = [m for m in history if m["role"] == "user"][-1:]
            return ""
        except (OSError, subprocess.SubprocessError, TypeError, ValueError):
            return ""
