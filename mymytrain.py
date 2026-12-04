import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # 加载200轮训练后的权重文件
    model = YOLO('/root/autodl-tmp/yolov8/runs/train/exp8/weights/last.pt')

    # 明确设置只额外训练100轮
    model.train(
        data='/root/autodl-tmp/yolov8/wheat.yaml',
        cache=False,
        imgsz=640,
        epochs=100,  # 这里设置为100，即额外训练的轮次
        single_cls=False,
        batch=8,
        close_mosaic=1,
        workers=0,
        device='0',
        optimizer='SGD',
        amp=False,
        project='runs/train',
        name='exp8_plus100',  # 名称中注明额外训练100轮
    )
