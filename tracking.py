import cv2
from ultralytics import YOLO

model = YOLO("yolo26n-pose.pt")
cam = cv2.VideoCapture(0)

while cam.isOpened():
    success, frame = cam.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)    #mirror flipping so its easier to deal with 

    result = model(frame, verbose=False)

    cv2.imshow("Vtuber-Model", frame)

    if cv2.waitKey(1) == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()