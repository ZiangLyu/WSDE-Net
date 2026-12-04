"""
把 FSD 测试集标签重映射到 Fire-8 类别空间
FSD: 0=smoke, 1=fire  ->  Fire-8: 0=fire, 1=default, 2=smoke
"""
import shutil
from pathlib import Path

# === 改成你的 FSD 测试集真实路径 ===
FSD_IMG_DIR   = Path("/root/autodl-tmp/yolov8/data/test/images")
FSD_LABEL_DIR = Path("/root/autodl-tmp/yolov8/data/test/labels")

# 输出目录
OUT_ROOT   = Path("/root/autodl-tmp/yolov8/cross_domain_eval/fire8_to_fsd")
OUT_IMG    = OUT_ROOT / "images" / "test"
OUT_LABEL  = OUT_ROOT / "labels" / "test"
OUT_IMG.mkdir(parents=True, exist_ok=True)
OUT_LABEL.mkdir(parents=True, exist_ok=True)

# FSD 类别 -> Fire-8 类别
REMAP = {0: 2, 1: 0}   # smoke:0->2, fire:1->0

# 1) 图片直接复制(或用软链节省空间)
for img in FSD_IMG_DIR.iterdir():
    if img.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        shutil.copy(img, OUT_IMG / img.name)
        # 软链替代: (OUT_IMG / img.name).symlink_to(img)

# 2) 标签重映射
n_files, n_boxes, n_skip = 0, 0, 0
for lbl in FSD_LABEL_DIR.glob("*.txt"):
    new_lines = []
    for line in lbl.read_text().strip().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        old_cls = int(parts[0])
        if old_cls not in REMAP:
            n_skip += 1
            continue
        parts[0] = str(REMAP[old_cls])
        new_lines.append(" ".join(parts))
        n_boxes += 1
    (OUT_LABEL / lbl.name).write_text("\n".join(new_lines) + "\n")
    n_files += 1

print(f"完成: {n_files} 个标签文件, {n_boxes} 个框, 跳过 {n_skip} 个未知类别")