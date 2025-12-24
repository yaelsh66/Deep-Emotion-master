# ייבוא הספריות הנדרשות
from fer import FER
import cv2

# יצירת אובייקט FER לזיהוי רגשות
emotion_detector = FER()

# יצירת אובייקט Haar Cascade לזיהוי פנים
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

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

    # דגימה כל 30 פריימים
    if frame_count % 30 == 0:
        # זיהוי פנים
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # המרת התמונה לשחור-לבן (gray scale)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        # ציור מלבן סביב כל פנים שנמצאו
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)  # מלבן ירוק סביב הפנים

        # זיהוי רגשות בפריים הנוכחי
        emotion_scores = emotion_detector.detect_emotions(frame)

        # אם יש רגשות שהתגלו, נקבל את הציונים
        if emotion_scores:
            scores = emotion_scores[0]["emotions"]

            # הצגת התוצאה על גבי הפריים
            top_emotion = max(scores, key=scores.get)
            top_score = scores[top_emotion]

            # הצגת טקסט על המסך
            cv2.putText(frame, f"Emotion: {top_emotion}, Score: {top_score:.2f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

            # פלט בזמן אמת (לוג בקונסולה)
            print(f"Detected Emotion: {top_emotion}, Score: {top_score:.2f}")

    frame_count += 1

    # הצגת הפריים
    cv2.imshow("Emotion Detection", frame)

    # לחיצה על מקש "q" תעצור את הווידאו
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# שחרור הווידאו וסגירת החלון
cap.release()
cv2.destroyAllWindows()
