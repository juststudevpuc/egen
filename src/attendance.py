import cv2
import datetime
import time

from .config import LOG_INTERVAL, DOWNSAMPLE
from .sheets_utils import get_sheet, SheetsLogger
from .face_utils import ArcFaceRecognizer
from .ui_utils import draw_overlay, draw_fps

def main():
    # 🎥 Camera setup
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return

    # 🧠 Load ArcFace recognizer
    recognizer = ArcFaceRecognizer(ctx_id=0)
    recognizer.load_known_faces()

    # 📄 Connect to Google Sheets
    sheet = get_sheet()
    logger = SheetsLogger(sheet, flush_interval_sec=LOG_INTERVAL)
    last_logged = {}

    # ⏱️ FPS tracking
    frame_count = 0
    fps = 0.0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Failed to read frame")
                break

            # 🔍 Detect and recognize faces
            detections = recognizer.process_frame(frame, downsample=DOWNSAMPLE)
            draw_overlay(frame, detections)

            # 📝 Log attendance with throttle
            now = datetime.datetime.now()
            for d in detections:
                name = d["name"]
                acc = d["accuracy_percent"]
                top, right, bottom, left = d["box"]

                if name not in last_logged or (now - last_logged[name]).seconds > LOG_INTERVAL:
                    logger.add([
                        name,
                        str(now),
                        f"x:{left},y:{top},w:{right-left},h:{bottom-top}",
                        f"accuracy:{acc}%"
                    ])
                    emoji = "✅" if name != "Unknown" else "❓"
                    print(f"{emoji} Logged {name} at {now} (accuracy {acc}%)")
                    last_logged[name] = now

            # 🎯 FPS calculation
            frame_count += 1
            if frame_count >= 10:
                end_time = time.time()
                fps = frame_count / (end_time - start_time)
                frame_count = 0
                start_time = time.time()

            draw_fps(frame, fps)
            cv2.imshow("Attendance (ArcFace)", frame)

            # 💾 Periodic flush
            logger.maybe_flush()

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("👋 Quitting...")
                break

    except KeyboardInterrupt:
        print("🛑 Interrupted by user")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.flush_async()
        print("📤 Logs flushed. Goodbye!")

if __name__ == "__main__":
    main()
