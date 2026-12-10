import cv2

# ESP32-S3 camera stream
CAMERA_URL = "http://192.168.1.190:81/stream"

# Connect to camera
cap = cv2.VideoCapture(CAMERA_URL)

if not cap.isOpened():
    print("ERROR: Cannot connect to camera")
    raise SystemExit(1)

print("Camera connected successfully!")

while True:
    success, frame = cap.read()

    if not success:
        print("Failed to read camera frame")
        break

    # Display actual video resolution
    height, width = frame.shape[:2]

    cv2.putText(
        frame,
        f"Resolution: {width}x{height}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("FocusBuddy Camera", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()