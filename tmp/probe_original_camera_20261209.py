"""Read one existing ESP32 stream frame in RAM; no files/images/cloud."""
import json
import time
import urllib.request

URL = "http://192.168.1.190:81/stream"
result = {"url": URL, "connected": False, "frame_decoded": False,
          "files_saved": 0, "ai_api_calls": 0}
try:
    with urllib.request.urlopen(URL, timeout=4) as response:
        result.update(connected=True, http_status=response.status,
                      content_type=response.headers.get("Content-Type", ""))
        data = b""; began = time.monotonic()
        while len(data) < 512*1024 and time.monotonic()-began < 5:
            part = response.read1(65536)
            if not part: break
            data += part
            start = data.find(b"\xff\xd8"); end = data.find(b"\xff\xd9", max(0, start))
            if start >= 0 and end > start:
                import cv2
                import numpy as np
                frame = cv2.imdecode(np.frombuffer(data[start:end+2], np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    result.update(frame_decoded=True, width=frame.shape[1], height=frame.shape[0])
                break
except Exception as error:
    result["error_type"] = type(error).__name__
print(json.dumps(result))
