# Import required libraries
from fer import FER
import cv2

# Create an FER object for emotion detection
emotion_detector = FER()

# Create a Haar Cascade object for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Capture video from the camera (0 refers to the default camera)
cap = cv2.VideoCapture(0)

# Variables to store emotion results
emotion_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# Create a window to display the video
cv2.namedWindow("Emotion Detection", cv2.WINDOW_NORMAL)

frame_count = 0
fps = 30  # Most webcams provide 30 FPS, but this can be changed if necessary

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Detect faces
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Convert the image to grayscale
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # Draw rectangles around detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Green rectangle around the face

    # Detect emotions in the current frame
    emotion_scores = emotion_detector.detect_emotions(frame)
    
    # If emotions are detected, retrieve the scores
    if emotion_scores:
        scores = emotion_scores[0]["emotions"]

        # Display the result on the frame
        top_emotion = max(scores, key=scores.get)
        cv2.putText(frame, f"Emotion: {top_emotion}, Score: {scores[top_emotion]:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        # In case no emotions are detected in the frame, set all emotions to zero
        scores = {label: 0 for label in emotion_labels}

    # Display the frame
    cv2.imshow("Emotion Detection", frame)

    # Press the "q" key to stop the video
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video and close the window
cap.release()
cv2.destroyAllWindows()
