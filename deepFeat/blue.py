import bluetooth

# כתובת ה-Bluetooth של ה-ESP32 (תוכל למצוא אותה על ידי סריקת מכשירים)
server_address = 'XX:XX:XX:XX:XX:XX'  # כתובת ה-MAC של ה-ESP32 שלך

# פתיחת חיבור ל-ESP32
sock = bluetooth.BluetoothSocket(bluetooth.RFCOMM)
sock.connect((server_address, 1))  # 1 הוא ה-channel (יכול להשתנות בהתאם להגדרה ב-ESP32)

# שליחה של נתונים ל-ESP32
message = "Hello from Python!"
sock.send(message)

# סגירת החיבור
sock.close()
