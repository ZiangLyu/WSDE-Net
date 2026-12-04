import cv2
from PIL import Image
from ultralytics import YOLO

model = YOLO("/root/autodl-tmp/yolov8/runs/train/exp32/weights/best.pt")
# accepts all formats - image/dir/Path/URL/video/PIL/ndarray. 0 for webcam
#results = model.predict(source="0")
results = model.predict(source="/root/autodl-tmp/yolov8/yolov8_dataset/valid/images/5008.jpg", show=True,save=True)  # Display preds. Accepts all YOLO predict arguments

