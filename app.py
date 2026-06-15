import cv2
from ultralytics import YOLO

# Load YOLOv8 pre-trained model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

print("[INFO] Starting webcam. Press 'q' to quit...")

while True:
    ret, frame = cap.read()

    if not ret:
        print("[ERROR] Failed to grab frame")
        break

    # Run object detection
    results = model(frame)

    # Draw results on frame
    annotated_frame = results[0].plot()

    # Display
    cv2.imshow("AI Object Detector", annotated_frame)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

print("[INFO] Webcam closed.")