"""
将 Fire-8 测试集的标注 class id 映射到 FSD 的类别空间,
用于"FSD训练权重 -> Fire-8测试"的跨数据集评测。

Fire-8 原始类别: 0=fire, 1=default(空类), 2=smoke
FSD 目标类别:    0=smoke, 1=fire
"""

import os
from pathlib import Path

# 路径配置
src_dir = Path(r"D:\代码\yolov8-main\fire-8\test\labels")
dst_dir = Path(r"D:\代码\yolov8-main\cross_domain_eval\fsd_to_fire8\labels")
dst_dir.mkdir(parents=True, exist_ok=True)

# id 映射:Fire-8 原 id -> FSD id
# 0(fire) -> 1(fire), 2(smoke) -> 0(smoke), 1(default) 丢弃
id_map = {0: 1, 2: 0}

total_files = 0
total_lines_kept = 0
total_lines_dropped = 0

for txt_file in src_dir.glob("*.txt"):
    new_lines = []
    with open(txt_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            old_id = int(parts[0])
            if old_id in id_map:
                parts[0] = str(id_map[old_id])
                new_lines.append(' '.join(parts))
                total_lines_kept += 1
            else:
                total_lines_dropped += 1

    # 即使 new_lines 为空也要写一个空文件,确保 image 和 label 一一对应
    with open(dst_dir / txt_file.name, 'w') as f:
        if new_lines:
            f.write('\n'.join(new_lines) + '\n')

    total_files += 1

print(f"处理标注文件数: {total_files}")
print(f"保留标注行(fire+smoke): {total_lines_kept}")
print(f"丢弃 default 标注行: {total_lines_dropped}")
print(f"输出目录: {dst_dir}")