from ultralytics import YOLO
from collections import Counter
from PIL import Image
import cv2
import numpy as np

MODEL = YOLO(r'D:\License_Plate\best_plate.pt')
CLASS_NAME = ["defect", "glass"]

def plate_defect(image):
    results = MODEL.predict(source=image, save=False, conf=0.3)[0]
    image_np = np.array(image)
    annotated_img = image_np.copy()

    plate_found = False  
    cropped_image = None  
    x1, y1, x2, y2 = 0, 0, 0, 0 
    labels_found = []

    for box in results.boxes:
        cls_id = int(box.cls)
        label = CLASS_NAME[cls_id]
        conf = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if label == "glass":  
            plate_found = True

        labels_found.append(f"{label} ({conf:.2f})")

        color = (0, 255, 0) if label == "glass" else (255, 0, 0)
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated_img, f"{label} [{conf:.2f}]", (x1, y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    
    if results.boxes:
        cropped_image = Image.fromarray(image_np[y1:y2+1, x1:x2+1, :])
    else:
        cropped_image = image  # fallback ke gambar asli

    summary = ", ".join(labels_found) if labels_found else "NO OBJECT DETECTED!" 

    if plate_found:
        status_html = (
            "<div style='padding:10px; background-color:#ffe5e5; color:#a30000;"
            "border-left: 6px solid #f00; font-weight:bold;'>PLATE DETECTED! PLEASE INSPECT!</div>"
        )
    else:
        status_html = (
            "<div style='padding:10px; background-color:#e6ffe6; color:#006600;"
            "border-left: 6px solid #0f0; font-weight:bold;'>NO PLATE! YEAY!</div>"
        )

    return Image.fromarray(annotated_img), cropped_image, status_html 