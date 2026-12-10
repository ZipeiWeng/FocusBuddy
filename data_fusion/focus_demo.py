"""Small deterministic, synthetic walkthrough of the four-source engine."""
from datetime import datetime, timedelta, timezone

from .focus_decision import TaskProfile
from .focus_evidence import Evidence


def demo_session():
    start = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    profile = TaskProfile.from_dict({
        "task_id": "iot_report_demo",
        "goal": "Review course material and write an IoT report.",
        "work_browser": [{"domain": "video.example", "title_contains": "course lecture"}],
        "unrelated_browser": [{"domain": "video.example", "title_contains": "comedy clips"}],
        "work_pc": [{"process": "word.exe", "title_contains": "iot report"}],
        "work_phone": [{"app": "Reference Reader"}],
        "unrelated_phone": [{"app": "Casual Games"}],
        "breaks": [{"start_utc": (start + timedelta(seconds=45)).isoformat(),
                    "end_utc": (start + timedelta(seconds=50)).isoformat()}],
    })
    evidence = []
    kinds = {"camera": "camera_sample", "pc": "pc_sample", "browser": "browser_event", "phone": "phone_event"}

    def add(source, second, **values):
        stamp = start + timedelta(seconds=second)
        evidence.append(Evidence(f"demo-{source}-{len(evidence) + 1}", source, stamp, stamp, kinds[source], values))

    def camera(second, phone=False):
        add("camera", second, status="ok", present=True,
            interaction="phone_near_hand" if phone else "unknown",
            interaction_source="local" if phone else None, pose_status="OK", model_version="demo-yolo26m")

    def desktop(second, *, browser=False, idle=0):
        add("pc", second, status="ok", process="chrome.exe" if browser else "word.exe",
            surface="browser_window" if browser else "application", title="" if browser else "IoT report",
            idle_seconds=idle)

    def web(second, title):
        add("browser", second, status="ok", process="chrome.exe", surface="main_tab",
            domain="video.example", title=title, event="page_activated")

    def phone(second, app):
        add("phone", second, status="active", app=app, event="opened", receipt_basis="receipt_only", delay_seconds=None)

    for second, title, idle in ((4, "Course lecture", 0), (9, "Comedy clips", 0), (14, "Course lecture", 90)):
        camera(second)
        desktop(second, browser=True, idle=idle)
        web(second, title)
    phone(5, "Casual Games")
    camera(19)
    desktop(19, idle=90)
    camera(24, phone=True)
    desktop(24, idle=90)
    phone(24, "Reference Reader")
    camera(29, phone=True)
    desktop(29)
    phone(29, "Casual Games")
    for second in (34, 39, 44):
        camera(second)
        desktop(second, browser=True)
        web(second, "Comedy clips")
    return profile, start, start + timedelta(seconds=50), evidence
