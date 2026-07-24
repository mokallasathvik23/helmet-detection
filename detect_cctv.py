from ultralytics import YOLO
import cv2

# COCO model
coco_model = YOLO("yolov8n.pt")

video_path = 0  # webcam

cap = cv2.VideoCapture(video_path)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = coco_model(frame)

    annotated = results[0].plot()

    cv2.imshow("H.D CCTV", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()