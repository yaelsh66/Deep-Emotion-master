# -*- coding: utf-8 -*-
"""
Emotion Detection Script using py-feat
This script detects facial expressions and emotions in an image using the py-feat library.
"""

# ייבוא הספריות הנדרשות
from feat import Fex
from feat.detector import Detector
import matplotlib.pyplot as plt

# יצירת אובייקט לגילוי הבעות פנים
face_detector = Detector(
    face_model="retinaface",   # ניתן לשנות למודל אחר כמו 'mtcnn'
    landmark_model="mobilefacenet",
    au_model="logistic",
    emotion_model="resmasknet"
)

# נתיב לתמונה לבדיקה (עדכני לנתיב בתיקייה שלך)
test_image = "path/to/your/image/im105.png"

# זיהוי הבעות פנים ורגשות
result = face_detector.detect_image(test_image)

# הדפסת התוצאות
print(result)

# הצגת התמונה עם הבעות הפנים המזוהות
result.plot_detections(image_path=test_image)
plt.show()
