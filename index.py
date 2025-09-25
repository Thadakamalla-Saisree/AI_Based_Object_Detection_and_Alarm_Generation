from flask import Flask, render_template, request,flash
import sqlite3
from flask import session
from flask import Response
import os
import sys
import numpy as np
from Object_detection import objectDetection
from werkzeug.utils import secure_filename
import warnings
from ultralytics import YOLO
import cv2
import winsound
import threading
import pygame

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = "1234"

model = YOLO('yolov8n.pt')

pygame.mixer.init()
pygame.mixer.music.load('alarm.wav') 
# Flag to keep track of whether the alarm is currently playing
alarm_playing = False

@app.route('/')
def index():
    return render_template('index.html')


@app.route("/detection")
def detection():
    return render_template("detection.html")



@app.route("/detection_object",methods =["GET", "POST"])
def detection_object():
    try:

        image = request.files['file']

        image.save("../ObjectDetection/test_image/test_img.jpg")

        image_path="../ObjectDetection/test_image/test_img.jpg"

        sts=objectDetection(image_path)

        if sts:

            import winsound

            # Frequency (Hz) and duration (milliseconds)
            frequency = 2500  # Set Frequency of the beep sound
            duration = 2000   # Set Duration of the beep in milliseconds (1 second)

            # Generate the beep sound
            winsound.Beep(frequency, duration)


            return render_template("detection_result.html")
        else:
            return render_template("detection.html",msg="No Persons are detected.")


    except Exception as e:
        print(e)

    return ""

    
@app.route("/live_detection")
def live_detection():
    

    return render_template("live_detection.html")


@app.route('/person_detection')
def person_detection():
    return Response(get_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


def get_frames():
    # Load the pre-trained YOLOv8 model
      # You can use other versions like 'yolov8s.pt', 'yolov8m.pt', etc.

    # Open the webcam (0 for default camera, or use a different index for an external camera)
    cap = cv2.VideoCapture(0)

    # Check if the camera opened correctly
    if not cap.isOpened():
        print("Error: Could not access the camera.")
        exit()

    # Process the camera feed frame by frame
    while True:
        ret, frame = cap.read()# Capture frame from the webcam
        height,width = frame.shape[:2]   
        if not ret:
            print("Error: Failed to capture image.")
            break

        # Use the YOLOv8 model to detect objects in the current frame
        results = model(frame)

        object_detected = False

        # Loop through the detections
        for r in results:
            for box in r.boxes:
                # Extract bounding box coordinates, class, and confidence score
                x1, y1, x2, y2 = box.xyxy[0]  # Bounding box coordinates
                confidence = box.conf[0]      # Confidence score
                cls = int(box.cls[0])         # Class index

                # Only display objects with confidence score above 90%
                if confidence > 0.80:
                    # Get the class name (optional, to display object names)
                    class_name = model.names[cls]

                    if class_name=="person":
                        object_detected = True
                                                # Draw the bounding box and label on the frame
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        label = f'{class_name}: {confidence:.2f}'
                        cv2.putText(frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # If an object is detected, play the alarm
        if object_detected:
            # Use threading to play the alarm sound asynchronously
            threading.Thread(target=play_alarm).start()
        else:
            cv2.putText(frame, "No Persons are detected", (100,height-120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            # Stop the alarm if no objects are detected
            stop_alarm()

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')  # concat frame one by one and show result
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()


# Function to play the alarm in a separate thread
def play_alarm():

    pygame.mixer.music.play()
    '''global alarm_playing
    if not alarm_playing:
        pygame.mixer.music.play()  # Play the alarm in a loop
        alarm_playing = True'''

# Function to stop the alarm
def stop_alarm():

    pygame.mixer.music.stop()
    '''global alarm_playing
    if alarm_playing:
        
        alarm_playing = False'''


if __name__ == '__main__':
    app.run(host="localhost", port=1234, debug=True)
