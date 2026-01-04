import cv2

def draw_overlay(frame, detections):
    # detections: list of dicts with keys {name, accuracy_percent, box}
    for d in detections:
        name = d["name"]
        acc = d["accuracy_percent"]
        (top, right, bottom, left) = d["box"]

        # Label bar (semi-transparent black)
        overlay = frame.copy()
        bar_top = max(0, top - 30)
        cv2.rectangle(overlay, (left, bar_top), (right, top), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Bounding box
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        # Text
        label = f"{name} ({acc}%)"
        cv2.putText(frame, label, (left + 6, top - 10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

def draw_fps(frame, fps):
    cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
