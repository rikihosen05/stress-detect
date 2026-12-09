from pathlib import Path
import re

p = Path("src/realtime/three_model_inference.py")
s = p.read_text(encoding="utf-8")

start = s.find("def capture_webcam(")
if start < 0:
    raise SystemExit("capture_webcam function not found.")

# Find the next top-level function or class.
matches = list(re.finditer(r"(?m)^(?:def |class )", s[start + 1:]))
if not matches:
    end = len(s)
else:
    end = start + 1 + matches[0].start()

replacement = '''
def capture_webcam(duration):
    import cv2
    import time

    camera = None
    backends = [
        ("DirectShow", cv2.CAP_DSHOW),
        ("Media Foundation", cv2.CAP_MSMF),
        ("Default", cv2.CAP_ANY),
    ]

    for backend_name, backend in backends:
        print(f"Trying webcam backend: {backend_name}")
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            # Warm up the camera and verify that frames are actually arriving.
            for _ in range(20):
                ret, frame = cap.read()
                if ret and frame is not None:
                    camera = cap
                    print(f"Webcam connected using {backend_name}.")
                    break
                time.sleep(0.1)

        if camera is not None:
            break
        cap.release()

    if camera is None:
        raise RuntimeError(
            "Webcam could not provide frames. Close Camera/Teams/Zoom and "
            "check Windows Settings > Privacy & security > Camera."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frames = []
    start_time = time.time()
    last_capture = 0.0
    duration = max(float(duration), 15.0)

    print("Webcam monitoring started. Keep your face visible.")
    print("Collecting at least 8 frames...")

    try:
        while time.time() - start_time < duration:
            ret, frame = camera.read()

            if not ret or frame is None:
                time.sleep(0.05)
                continue

            now = time.time()
            if now - last_capture >= 0.12:
                frames.append(frame.copy())
                last_capture = now

            cv2.putText(
                frame,
                f"Captured frames: {len(frames)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            cv2.imshow("Stress Detection - Webcam", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") and len(frames) >= 8:
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Total webcam frames captured: {len(frames)}")

    if len(frames) < 8:
        raise RuntimeError(
            f"Only {len(frames)} frames received from webcam. "
            "Check camera permissions or try another camera."
        )

    return frames
'''

p.write_text(s[:start] + replacement.lstrip() + "\n\n" + s[end:].lstrip(), encoding="utf-8")
print("capture_webcam() successfully replaced.")
