import cv2
import time
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

model = YOLO("yolov8n.pt")
 
class_names = model.names

tracker =  DeepSort(max_age=30)

cap = cv2.VideoCapture("test.mp4")

if not cap.isOpened() :
    print("Error opening file")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

out = cv2.VideoWriter(
    "outputs/output.mp4",
    fourcc,fps,(width,height)
)

prev_time = 0

while True:
    success , frame = cap.read()

    if not success:
        break

    current_time = time.time()
    fps_display = 1/current_time-prev_time+0.00001

    prev_time = current_time

    results = model(frame , verbose = False)

    detections = []

    for result in results:
        boxes = result.boxes

        for box in boxes:

            confidence = float(box.conf[0])

            if confidence < 0.5:
                continue

            class_id = int(box.cls[0])

            x1, y1, x2, y2 = box.xyxy[0]

            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)

            width_box = x2 - x1
            height_box = y2 - y1

            detections.append(
                ([x1, y1, width_box, height_box],
                    confidence,
                    class_id
                )
            )

    tracks = tracker.update_tracks(
        detections,
        frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id

        ltrb = track.to_ltrb()

        x1, y1, x2, y2 = map(int, ltrb)

        class_id = track.get_det_class()

        if class_id is None:
            label = "Object"
        else:
            label = class_names[class_id]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"{label} ID:{track_id}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.putText(
        frame,
        f"FPS: {int(fps_display)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )
    display_frame = cv2.resize(frame,(650,480))
    cv2.imshow("Object Tracking", display_frame)
    #out.write(display_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
        
cap.release()
out.release()
cv2.destroyAllWindows()