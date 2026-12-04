"""
跨数据集评测:FSD 训练权重 -> Fire-8 测试集
"""
from ultralytics import YOLO

WEIGHTS = "/root/autodl-tmp/yolov8/runs/result/exp158-WTconv lr0 0.05 3090/weights/best.pt"
DATA    = "/root/autodl-tmp/yolov8/cross_domain_eval/fsd_to_fire8/data.yaml"
PROJECT = "/root/autodl-tmp/yolov8/cross_domain_eval/results"
NAME    = "exp158_fsd_to_fire8"

def main():
    model = YOLO(WEIGHTS)

    metrics = model.val(
        data=DATA,
        split="test",
        imgsz=640,
        batch=16,
        conf=0.001,
        iou=0.6,
        save_json=True,
        plots=True,
        project=PROJECT,
        name=NAME,
        exist_ok=True,
    )

    print("\n" + "=" * 60)
    print("跨域评测结果: FSD 训练权重 -> Fire-8 测试集")
    print("=" * 60)
    print(f"mAP50      : {metrics.box.map50:.4f}")
    print(f"mAP50-95   : {metrics.box.map:.4f}")
    print(f"Precision  : {metrics.box.mp:.4f}")
    print(f"Recall     : {metrics.box.mr:.4f}")
    print("-" * 60)
    names = model.names
    for i, ap50 in enumerate(metrics.box.ap50):
        ap = metrics.box.ap[i]
        print(f"  [{i}] {names[i]:<8s}  AP50={ap50:.4f}  AP50-95={ap:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    main()