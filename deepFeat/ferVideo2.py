# ייבוא הספריות הנדרשות
from fer import FER
import cv2
import matplotlib.pyplot as plt

# נתיב לקובץ הווידאו לבדיקה (עדכן בהתאם למיקום במחשב שלך)
test_video = r'C:\Users\User\Desktop\WhatsApp Video 2024-12-10 at 12.46.12.mp4'

# יצירת אובייקט FER לזיהוי רגשות
emotion_detector = FER()

# קריאת הווידאו
cap = cv2.VideoCapture(test_video)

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
fps = cap.get(cv2.CAP_PROP_FPS)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # זיהוי רגשות בפריים הנוכחי
    detected_faces = emotion_detector.detect_emotions(frame)
    
    if detected_faces:
        for face in detected_faces:
            # ציור מלבן סביב הפנים
            x, y, w, h = face["box"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # קבלת הציון הממוצע עבור כל רגש בפריים
            scores = face["emotions"]
            for label in emotion_labels:
                emotions_data[label].append(scores[label])
            
            # הצגת התוצאה על גבי המלבן
            top_emotion = max(scores, key=scores.get)
            cv2.putText(frame, f"{top_emotion}: {scores[top_emotion]:.2f}",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
    else:
        for label in emotion_labels:
            emotions_data[label].append(0)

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

# יצירת גרף המראה את הרגשות לאורך הזמן
plt.figure(figsize=(10, 6))
for label in emotion_labels:
    plt.plot(frame_times, emotions_data[label], label=label)

plt.xlabel("Time (s)")
plt.ylabel("Emotion Score")
plt.title("Emotion Scores Over Time")
plt.legend()
plt.grid()
plt.show()
