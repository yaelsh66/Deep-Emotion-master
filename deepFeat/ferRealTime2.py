# ייבוא הספריות הנדרשות
from fer import FER
import cv2

# יצירת אובייקט FER לזיהוי רגשות
emotion_detector = FER()

# קריאת הווידאו מהמצלמה (0 מציין את המצלמה הראשית במחשב)
cap = cv2.VideoCapture(0)

# משתנים לאחסון תוצאות
emotion_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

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

        # הצגת התוצאה על גבי הפריים
        top_emotion = max(scores, key=scores.get)
        cv2.putText(frame, f"Emotion: {top_emotion}, Score: {scores[top_emotion]:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        # במקרה שאין רגשות שהתגלו בפריים, יש להוסיף אפס לכל רגש
        scores = {label: 0 for label in emotion_labels}

    # הצגת הפריים
    cv2.imshow("Emotion Detection", frame)

    # לחיצה על מקש "q" תעצור את הווידאו
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# שחרור הווידאו וסגירת החלון
cap.release()
cv2.destroyAllWindows()
