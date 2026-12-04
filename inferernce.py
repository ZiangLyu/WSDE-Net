from ultralytics import YOLO
import torch

model = YOLO("/root/autodl-tmp/yolov8/runs/result/其他对比实验/exp8-yolov10n/weights/best.pt")

# 先预热:跑几十次让 GPU 进入稳定状态
dummy = torch.zeros(1, 3, 640, 640).cuda()
for _ in range(50):
    model.predict(dummy, verbose=False)

# 再正式测
results = model.val(data="/root/autodl-tmp/yolov8/wheat.yaml", batch=1, imgsz=640, device=0)
# 看输出里的 speed: inference 那一项 (ms)
# FPS = 1000 / inference_ms