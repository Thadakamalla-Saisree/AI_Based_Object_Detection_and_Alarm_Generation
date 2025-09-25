
import cv2
from ultralytics import YOLO

def objectDetection(testimg):
    # Load the pre-trained YOLOv8 model
    model = YOLO('yolov8n.pt')  # You can use other versions like 'yolov8s.pt', 'yolov8m.pt', etc.

    results = model(testimg)

    test_img=cv2.imread(testimg)
   
    pre_class_name=""
    class_name=""
    # Loop through the detections
    for r in results:
        print("1")
        for box in r.boxes:
            print("2")
            # Extract bounding box coordinates, class, and confidence score
            x1, y1, x2, y2 = box.xyxy[0]  # Bounding box coordinates
            confidence = box.conf[0]      # Confidence score
            cls = int(box.cls[0])  

            print("cls=",cls)       # Class index

            # Only display objects with confidence score above 90%
            if confidence > 0.80:
                # Get the class name (optional, to display object names)
                class_name = model.names[cls]
                #print(class_name)

                if class_name=="person":
                    pre_class_name="person"
                    # Draw the bounding box and label on the frame
                    cv2.rectangle(test_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    label = f'{class_name}: {confidence:.2f}'
                    cv2.putText(test_img, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    cv2.imwrite("../ObjectDetection/static/detection.jpg", test_img)

    if pre_class_name=="person":
        return True
    else:
        return False



#objectDetection("p.jpeg")#
