"""Client for the authenticated Loopy v12.3 private-LAN interface."""

from __future__ import annotations

import ipaddress
import json
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4
import zipfile


MAX_WAV_BYTES = 44 + 12 * 16000 * 2
_MAX_JSON_BYTES = 65536
_LAN = tuple(ipaddress.ip_network(value) for value in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))


class RobotError(Exception):
    def __init__(self, message, *, status=None):
        super().__init__(message)
        self.status = status


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RobotError("robot_redirect_refused")


def _origin(address):
    url = urlsplit(address if "://" in address else "http://" + address)
    try:
        ip = ipaddress.IPv4Address(url.hostname)
        port = url.port
    except (ValueError, TypeError) as exc:
        raise ValueError("Enter the ESP32's private IPv4 address") from exc
    if (url.scheme != "http" or port not in (None, 80) or url.username or url.password or
            url.path not in ("", "/") or url.query or url.fragment or not any(ip in net for net in _LAN)):
        raise ValueError("Enter the ESP32's private IPv4 address on port 80")
    return f"http://{ip}"


def token_from_firmware_zip(path):
    """Read only the control token from an explicitly supplied archive, in memory."""
    with zipfile.ZipFile(path) as archive:
        headers = [entry for entry in archive.infolist() if entry.filename.rsplit("/", 1)[-1] == "WiFiSettings.h"]
        if len(headers) != 1 or headers[0].file_size > 8192:
            raise ValueError("No unique WiFiSettings.h was found in that archive")
        content = archive.read(headers[0]).decode("utf-8-sig")
    match = re.search(r'^\s*(?:(?:static|inline)\s+)?(?:const|constexpr)\s+char\s+CONTROL_TOKEN\s*\[\s*\]\s*=\s*"([^"\r\n\\]+)"\s*;',
                      content, re.MULTILINE)
    if not match or match[1].upper().startswith(("YOUR_", "REPLACE_", "CHANGE_")):
        raise ValueError("Set the current board control token in the hidden input")
    return match[1]


class LoopyClient:
    def __init__(self, address, token=None, *, timeout=2.0, opener=None):
        self.address = _origin(address)
        if token is not None and not re.fullmatch(r"[ -~]{1,128}", token):
            raise ValueError("Invalid board control token format")
        self._token = token
        self._timeout = timeout
        self._open = opener or build_opener(ProxyHandler({}), _NoRedirect()).open

    def _request(self, path, *, body=None, content_type=None, wav=False, authenticated=True):
        headers = {"Accept": "audio/wav" if wav else "application/json"}
        if authenticated:
            if not self._token:
                raise RobotError("robot_token_required")
            headers["X-FocusBuddy-Token"] = self._token
        if content_type:
            headers["Content-Type"] = content_type
        req = Request(self.address + path, data=body, headers=headers)
        limit = MAX_WAV_BYTES if wav else _MAX_JSON_BYTES
        try:
            with self._open(req, timeout=self._timeout) as response:
                data = response.read(limit + 1)
        except HTTPError as exc:
            exc.close()
            raise RobotError(f"robot_http_{exc.code}", status=exc.code) from None
        except (URLError, TimeoutError, OSError) as exc:
            raise RobotError("robot_unreachable") from exc
        if len(data) > limit:
            raise RobotError("robot_response_too_large")
        if wav:
            if len(data) < 46 or data[:4] != b"RIFF" or len(data) != 8 + int.from_bytes(data[4:8], "little"):
                raise RobotError("robot_recording_incomplete")
            return data
        try:
            value = json.loads(data)
        except (ValueError, UnicodeError) as exc:
            raise RobotError("robot_invalid_json") from exc
        if not isinstance(value, dict) or value.get("ok") is False:
            raise RobotError("robot_invalid_response")
        return value

    def status(self):
        return self._request("/status", authenticated=False)

    def state(self):
        state = self._request("/api/state")
        revision = state.get("task_revision")
        if state.get("firmware") != "Loopy v12.3" or type(revision) is not int or revision < 0:
            raise RobotError("robot_firmware_contract_mismatch")
        return state

    def events(self, after):
        return self._request("/api/events?" + urlencode({"after": after}))

    def form(self, path, **fields):
        return self._request(path, body=urlencode(fields).encode("ascii"),
                             content_type="application/x-www-form-urlencoded")

    def event(self, event, **fields):
        return self.form("/api/event", event=event, request_id=uuid4().hex, **fields)

    def recording(self, sequence):
        return self._request("/api/mic.wav?" + urlencode({"seq": sequence}), wav=True)

    def voice_text(self, sequence, revision, text):
        return self.form("/api/voice/text", recording_seq=sequence, task_revision=revision,
                         text=text, request_id=uuid4().hex)

    def play(self, wav, *, revision, purpose, reply=False, context=None):
        if (not 46 <= len(wav) <= MAX_WAV_BYTES or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE" or
                purpose not in ("chat", "clarification", "control", "alarm")):
            raise ValueError("Invalid Loopy audio payload")
        boundary = uuid4().hex
        parts = []
        fields = {"task_revision": revision, "purpose": purpose, "reply": int(reply)}
        if context:
            fields["context"] = context
        for name, value in fields.items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
        parts.extend((f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="reply.wav"\r\n'
                      'Content-Type: audio/wav\r\n\r\n'.encode(), wav, f'\r\n--{boundary}--\r\n'.encode()))
        return self._request("/api/audio/play", body=b"".join(parts),
                             content_type=f"multipart/form-data; boundary={boundary}")
