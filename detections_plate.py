from ultralytics import YOLO
from collections import Counter
from PIL import Image
import cv2
import numpy as np
import easyocr  # ✅ Tambahkan import EasyOCR

MODEL = YOLO(r'D:\License_Plate\best_plate.pt')
CLASS_NAME = ["defect", "glass"]

# ✅ Inisialisasi EasyOCR di luar fungsi
READER = easyocr.Reader(['en','id']) 

def plate_defect(image):
    results = MODEL.predict(source=image, save=False, conf=0.3)[0]
    image_np = np.array(image)
    annotated_img = image_np.copy()

    plate_found = False
    cropped_image = image  # Default fallback
    x1, y1, x2, y2 = 0, 0, 0, 0
    labels_found = []
    plate_text = "Pelat tidak terdeteksi" # ✅ Default teks OCR

    for box in results.boxes:
        cls_id = int(box.cls)
        label = CLASS_NAME[cls_id]
        conf = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if label == "glass":  # (Sesuaikan dengan class pelat nomor kamu)
            plate_found = True

        labels_found.append(f"{label} ({conf:.2f})")

        color = (0, 255, 0) if label == "glass" else (255, 0, 0)
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated_img, f"{label} [{conf:.2f}]", (x1, y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # ✅ Proses Crop dan OCR
    if results.boxes:
        cropped_array = image_np[y1:y2+1, x1:x2+1, :]
        cropped_image = Image.fromarray(cropped_array)
        
        # Jalankan EasyOCR pada area yang di-crop
        ocr_result = READER.readtext(cropped_array)
        
        if ocr_result:
            # Menggabungkan semua teks yang terdeteksi
            plate_text = " ".join([res[1] for res in ocr_result])
        else:
            plate_text = "Teks tidak terbaca"

    summary = ", ".join(labels_found) if labels_found else "NO OBJECT DETECTED!"

    # Pastikan untuk me-return teks OCR sebagai elemen ke-4
    return Image.fromarray(annotated_img), cropped_image, summary, plate_text