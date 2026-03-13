import cv2

# Load the video
cap = cv2.VideoCapture("los_angeles.mp4")

# Check if video opened successfully
if not cap.isOpened():
    print("Error: Could not open video file.")
    exit()

# Create background subtractor
object_detector = cv2.createBackgroundSubtractorMOG2(
    history=100,
    varThreshold=40
)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Reached end of video.")
        break

    # Apply background subtraction
    mask = object_detector.apply(frame)

    # Display results
    cv2.imshow("Frame", frame)
    cv2.imshow("Mask", mask)

    # Exit on ESC
    if cv2.waitKey(30) == 27:
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
