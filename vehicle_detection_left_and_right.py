import cv2

#loads video
capture = cv2.VideoCapture("vehicle_detection/cars_moving_left_and_right.mp4")
#loading machine learning model
ml_model = cv2.CascadeClassifier("vehicle_detection/cars.xml") 

while True:
    # capture.read returns two values, whether or not the video exists(0 or 1), and the frame of the video
    return_value,frames = capture.read()
    #converts every part of the video into greyscale, frame by frame
    grey = cv2.cvtColor(frames,cv2.COLOR_BGR2GRAY)
    #detect all sizes of vehicles
    cars = ml_model.detectMultiScale(grey,1.1,1)
    #for loop is to draw the rectangle around the cars, last entries are for colour and line thickness
    for (x,y,width,height) in cars:
        cv2.rectangle(frames,(x,y),(x+width,y+height),(0,0,255),4)
    cv2.imshow("Car_Detection",frames)
    #"27" is related to the escape key, 33 means pressing a specific key
    if cv2.waitKey(33) == 27:
        break

cv2.destroyAllWindows()













