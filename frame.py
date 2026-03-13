import cv2
import numpy as np
cap=cv2.VideoCapture(r"los_angeles.mp4")
_,frame=cap.read()

cv2.imshow("frame",frame)
cv2.waitKey(0)
# video is the collection of image which combine to form one video

import cv2

import numpy as np

cap=cv2.VideoCapture(r"los_angeles.mp4")

while True:
    _, frame = cap.read()
    cv2.imshow("Frame", frame)
    cv2.waitKey(0)

    
# it will display the complete video

import cv2

import numpy as np

cap = cv2.VideoCapture(r'los_angeles.mp4')

while True:
    _, frame = cap.read()
    
    cv2.imshow("Frame", frame)
    
    key = cv2.waitKey(1)
    if key == 27:
        break
    
cap.release()
cv2.destroyAllWindows()
