from ultralytics import YOLO
import cv2

helmet_model = YOLO("models/helmet.pt")
coco_model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    helmet_results = helmet_model(frame, verbose=False)
    coco_results = coco_model(frame, verbose=False)

    frame1 = helmet_results[0].plot()

    cv2.imshow("H.D Helmet Violation System", frame1)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()