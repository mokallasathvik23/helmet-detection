from ultralytics import YOLO
import easyocr
import cv2
import os
from datetime import datetime

# Load models
helmet_model = YOLO("models/helmet.pt")
plate_model = YOLO("models/plate.pt")

# OCR Reader
reader = easyocr.Reader(['en'])

# Create violations folder if missing
if os.path.isfile("violations"):
    os.remove("violations")

os.makedirs("violations", exist_ok=True)

# Webcam
cap = cv2.VideoCapture("videos/InShot_20260605_124210476.mp4")
if not cap.isOpened():
    print("Video could not be opened")
    exit()
# Confidence threshold
CONF_THRESHOLD = 0.90

print("H.D System Started...")
print("Press Q to Quit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Helmet Detection
    helmet_results = helmet_model(frame, verbose=False)

    annotated = frame.copy()

    violation = False

    names = helmet_model.names

    for box in helmet_results[0].boxes:

        conf = float(box.conf[0])

        # Ignore low confidence predictions
        if conf < CONF_THRESHOLD:
            continue

        cls = int(box.cls[0])

        label = names[cls]

        print(f"{label} {conf:.2f}")

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        color = (0, 255, 0)

        if "Without" in label:
            color = (0, 0, 255)
            violation = True

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            annotated,
            f"{label} {conf:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # If No Helmet Found
    if violation:

        print("NO HELMET DETECTED")

        plate_results = plate_model(frame, verbose=False)

        for plate_box in plate_results[0].boxes:

            x1, y1, x2, y2 = map(int, plate_box.xyxy[0])

            plate_crop = frame[y1:y2, x1:x2]

            plate_no = "UNKNOWN"

            try:

                result = reader.readtext(
                    plate_crop,
                    detail=0
                )

                if len(result) > 0:
                    plate_no = " ".join(result)

            except Exception:
                pass

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            filename = f"violations/{timestamp}.jpg"

            cv2.imwrite(
                filename,
                frame
            )

            print(
                f"VIOLATION SAVED | Plate: {plate_no}"
            )

    cv2.imshow(
        "H.D Final System",
        annotated
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()