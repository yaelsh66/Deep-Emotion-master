# ייבוא הספריות הנדרשות
from fer import FER
from PIL import Image
import matplotlib.pyplot as plt

# נתיב לתמונה לבדיקה (עדכן בהתאם למיקום במחשב שלך)
test_image = r'C:\Users\User\Desktop\20150120_132855.jpg'


# טעינת התמונה
im = Image.open(test_image)

# הצגת התמונה
f, ax = plt.subplots()
ax.imshow(im)

# יצירת אובייקט FER לזיהוי רגשות
emotion_detector = FER()

# ביצוע זיהוי רגשות בתמונה
emotion, score = emotion_detector.top_emotion(test_image)

# הצגת התוצאה
print(f"Detected Emotion: {emotion} with score: {score}")

# הצגת התמונה עם תוצאה
ax.set_title(f"Emotion: {emotion}, Score: {score}")
plt.show()
