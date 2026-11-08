"""FocusBuddy - Phase 1 PC activity logger (Windows).

Collects only foreground application *process names* and seconds since last
keyboard/mouse input. It does NOT collect screenshots, typed text, URLs, or
window titles. Samples every 2 seconds by default.

Run: py -m pip install psutil
     py focusbuddy_pc_logger.py
Stop: Ctrl+C
"""

import csv
import ctypes
from ctypes import wintypes
from datetime import datetime
from pathlib import Path
import sys
import time

try:
    import psutil
except ImportError:
    raise SystemExit("Missing dependency. Install with: py -m pip install psutil")

SAMPLE_INTERVAL_SECONDS = 2.0
DATA_FOLDER = Path(__file__).resolve().parent / "data"

if sys.platform != "win32":
    raise SystemExit("This starter script is for Windows 10/11 only.")

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

user32.GetForegroundWindow.argtypes = ()
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
user32.GetWindowThreadProcessId.restype = wintypes.DWORD

class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]

user32.GetLastInputInfo.argtypes = (ctypes.POINTER(LASTINPUTINFO),)
user32.GetLastInputInfo.restype = wintypes.BOOL
kernel32.GetTickCount.argtypes = ()
kernel32.GetTickCount.restype = wintypes.DWORD


def foreground_app_name():
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return "unknown"
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return "unknown"
    try:
        return psutil.Process(pid.value).name().lower()
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return "unavailable"


def idle_seconds():
    last = LASTINPUTINFO()
    last.cbSize = ctypes.sizeof(last)
    if not user32.GetLastInputInfo(ctypes.byref(last)):
        return None
    elapsed_ms = (int(kernel32.GetTickCount()) - int(last.dwTime)) & 0xFFFFFFFF
    return round(elapsed_ms / 1000, 1)


def save_row(timestamp, app, idle):
    DATA_FOLDER.mkdir(exist_ok=True)
    path = DATA_FOLDER / f"pc_activity_{timestamp.strftime('%Y-%m-%d')}.csv"
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp_local", "timestamp_unix_ms", "source", "app_process", "idle_seconds"])
        writer.writerow([
            timestamp.isoformat(timespec="seconds"),
            int(timestamp.timestamp() * 1000),
            "pc",
            app,
            "" if idle is None else idle,
        ])
    return path


def main():
    print("FocusBuddy PC logger is running. Interval: 2 seconds.")
    print("Only app process names and idle time are saved. Ctrl+C to stop.\n")
    try:
        while True:
            now = datetime.now().astimezone()
            app = foreground_app_name()
            idle = idle_seconds()
            save_row(now, app, idle)
            print(f"{now.strftime('%H:%M:%S')} | app: {app:<24} | idle: {idle}s", flush=True)
            time.sleep(SAMPLE_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("\nStopped. Data is saved in the 'data' folder.")


if __name__ == "__main__":
    main()
