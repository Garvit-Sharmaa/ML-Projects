import os
import cv2

script_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(script_dir, "captures")
os.makedirs(output_dir, exist_ok=True)

video = cv2.VideoCapture(0)
faceCascade = cv2.CascadeClassifier(os.path.join(script_dir, "dataset", "haarcascade_frontalface_default.xml"))
smileCascade = cv2.CascadeClassifier(os.path.join(script_dir, "dataset", "haarcascade_smile.xml"))

cnt = 1
max_captures = 3

while True:
    success, img = video.read()
    if not success or img is None:
        break

    grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = faceCascade.detectMultiScale(grayImg, 1.1, 4)
    keyPressed = cv2.waitKey(1)

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), 3)
        face_roi_gray = grayImg[y:y + h, x:x + w]
        smiles = smileCascade.detectMultiScale(face_roi_gray, 1.8, 15)
        for (sx, sy, sw, sh) in smiles:
            cv2.rectangle(img, (x + sx, y + sy), (x + sx + sw, y + sy + sh), (100, 100, 100), 5)
            if cnt <= max_captures:
                path = os.path.join(output_dir, f'smile_{cnt}.jpg')
                cv2.imwrite(path, img)
                print(f"Image {cnt} Saved to {path}")
                cnt += 1
            break

    cv2.imshow('live video', img)
    if (keyPressed & 0xFF == ord('q')) or cnt > max_captures:
        break

video.release()
cv2.destroyAllWindows()
