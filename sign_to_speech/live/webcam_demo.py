from __future__ import annotations

import sys
import cv2

WINDOW_NAME = "Signify: sign to speech"

def process_frame(frame, timestamp_ms: int):
    #Note: Still have to implement hand detection, find points, retain last 64 frames
    return frame

def main() -> None:
    source = sys.argv[1] if len(sys.argv) > 1 else "0"
    is_camera = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_camera else source)
    if not cap.isOpened():
        print(f"Could not open {source!r}.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_number = 0
  
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if is_camera:
            frame = cv2.flip(frame, 1)
        timestamp_ms = int(frame_number * 1000 / fps)
        frame_number += 1

        frame = process_frame(frame, timestamp_ms)
        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
