from ultralytics import YOLO
import cv2

# Load Helmet Model
model = YOLO("models/helmet.pt")

# Video Path
video_path = input("Enter video path: ").strip().replace('"', '')

print(f"\nOpening Video: {video_path}")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Could not open video")
    exit()

CONFIDENCE = 0.50

while True:

    ret, frame = cap.read()

    if not ret:
        print("\nVideo Finished")
        break

    # Resize frame for better distant detection
    frame_resized = cv2.resize(frame, (1280, 720))

    # Helmet Detection
    results = model(
        frame_resized,
        conf=CONFIDENCE,
        imgsz=1280,
        verbose=False
    )

    annotated = results[0].plot()

    detection_found = False

    for box in results[0].boxes:

        detection_found = True

        cls = int(box.cls[0])
        conf = float(box.conf[0])

        label = model.names[cls]

        print(
            f"{label} | Confidence: {conf:.2f}"
        )

    if not detection_found:
        print("No Helmet Detection")

    cv2.putText(
        annotated,
        f"Confidence: {CONFIDENCE}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "H.D Helmet Detection",
        annotated
    )

    key = cv2.waitKey(25)

    if key & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()