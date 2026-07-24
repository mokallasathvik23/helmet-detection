from ultralytics import YOLO
import cv2

model = YOLO("models/helmet.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))

    results = model(
        frame,
        conf=0.50,
        imgsz=1280,
        verbose=False
    )

    annotated = results[0].plot()

    cv2.imshow(
        "H.D Webcam Detection",
        annotated
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()