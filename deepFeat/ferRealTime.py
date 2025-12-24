# ייבוא הספריות הנדרשות
from fer import FER
import cv2
import matplotlib.pyplot as plt

# יצירת אובייקט FER לזיהוי רגשות
emotion_detector = FER()

# קריאת הווידאו מהמצלמה (0 מציין את המצלמה הראשית במחשב)
cap = cv2.VideoCapture(0)

# משתנים לאחסון תוצאות
frame_times = []
emotions_data = {}

# יצירת מילון לשמירת ציונים עבור רגשות שונים
emotion_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
for label in emotion_labels:
    emotions_data[label] = []

# הגדרת חלון להצגת וידאו
cv2.namedWindow("Emotion Detection", cv2.WINDOW_NORMAL)

frame_count = 0
fps = 30  # ברוב המקרים, מצלמות רשת מספקות FPS של 30, תוכל לשנות לפי הצורך

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # זיהוי רגשות בפריים הנוכחי
    emotion_scores = emotion_detector.detect_emotions(frame)
    
    # אם יש רגשות שהתגלו, נקבל את הציונים
    if emotion_scores:
        scores = emotion_scores[0]["emotions"]
        for label in emotion_labels:
            emotions_data[label].append(scores[label])

        # הצגת התוצאה על גבי הפריים
        top_emotion = max(scores, key=scores.get)
        cv2.putText(frame, f"Emotion: {top_emotion}, Score: {scores[top_emotion]:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        # במקרה שאין רגשות שהתגלו בפריים, יש להוסיף אפס לכל רגש
        for label in emotion_labels:
            emotions_data[label].append(0)
        scores = {label: 0 for label in emotion_labels}

    # חישוב הזמן בפריים הנוכחי
    frame_times.append(frame_count / fps)
    frame_count += 1

    # הצגת הפריים
    cv2.imshow("Emotion Detection", frame)

    # לחיצה על מקש "q" תעצור את הווידאו
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# שחרור הווידאו וסגירת החלון
cap.release()
cv2.destroyAllWindows()

# יצירת דיאגרמת ברים המראה את הרגשות לאורך הזמן
plt.figure(figsize=(10, 6))
for idx, label in enumerate(emotion_labels):
    plt.bar(frame_times, emotions_data[label], width=0.05, label=label, alpha=0.7, bottom=idx)

plt.xlabel("Time (s)")
plt.ylabel("Emotion Score")
plt.title("Emotion Scores Over Time")
plt.legend()
plt.grid(True)
plt.show()
