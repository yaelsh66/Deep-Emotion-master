# ייבוא הספריות הנדרשות
from fer import FER
import cv2
import matplotlib.pyplot as plt

# נתיב לקובץ הווידאו לבדיקה (עדכן בהתאם למיקום במחשב שלך)
test_video = r'C:\Users\User\Desktop\VIDEO0045.mp4'

# יצירת אובייקט FER לזיהוי רגשות
emotion_detector = FER()

# קריאת הווידאו
cap = cv2.VideoCapture(test_video)

# יצירת חלון להצגת הווידאו
plt.ion()
fig, ax = plt.subplots()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # המרת הפריים לאפור כדי לבצע זיהוי בצורה טובה יותר
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # זיהוי רגשות בפריים הנוכחי
    emotion, score = emotion_detector.top_emotion(frame)

    # הצגת התוצאה על הפריים
    ax.clear()  # מנקה את התמונה הקודמת
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax.set_title(f"Emotion: {emotion}, Score: {score}")

    # הצגת התמונה בזמן אמת
    plt.pause(0.1)

# סגירת הווידאו
cap.release()
plt.ioff()
plt.show()
