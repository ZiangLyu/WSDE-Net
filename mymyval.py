import warnings
from ultralytics import YOLO

# 忽略警告
warnings.filterwarnings('ignore')

# 加载训练好的模型权重
model = YOLO('/root/autodl-tmp/yolov8/runs/train/exp8_plus100/weights/best.pt')

# 开始验证过程
results = model.val(
    data='/root/autodl-tmp/yolov8/wheat.yaml',  # 验证数据集配置文件
    imgsz=640,
    batch=16,
    device='0',
    close_mosaic=0,
    project='runs/val',
    name='exp',
    cache=False,  # 禁用缓存，确保加载最新配置
    amp=True,
    workers=0,
    single_cls=False,
)

# 打印验证结果（根据Metric对象的实际属性调整）
print("验证指标：")
print(f"平均精度 (mP): {results.box.mp:.4f}")  # 平均精度（mean precision）
print(f"平均召回率 (mR): {results.box.mr:.4f}")  # 平均召回率（mean recall）
print(f"mAP50: {results.box.map50:.4f}")        # mAP@50
print(f"mAP50-95: {results.box.map:.4f}")       # mAP@50-95

# 打印每个类别的指标
print("\n各类别指标：")
for i, c in enumerate(results.names):
    # 获取每个类别的精度、召回率、mAP50、mAP50-95
    precision = results.box.p[i] if i < len(results.box.p) else 0.0
    recall = results.box.r[i] if i < len(results.box.r) else 0.0
    ap50 = results.box.ap50[i] if i < len(results.box.ap50()) else 0.0
    ap = results.box.ap[i] if i < len(results.box.ap()) else 0.0
    print(f"类别 {i} ({c}):")
    print(f"  精度 (Precision): {precision:.4f}")
    print(f"  召回率 (Recall): {recall:.4f}")
    print(f"  mAP50: {ap50:.4f}")
    print(f"  mAP50-95: {ap:.4f}")