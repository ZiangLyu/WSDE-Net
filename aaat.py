import os

label_dir = "/root/autodl-tmp/yolov8/fire-8/valid/labels"  # 验证集标签目录
invalid_files = []
for filename in os.listdir(label_dir):
    if filename.endswith(".txt"):
        with open(os.path.join(label_dir, filename), "r") as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:  # 有效标注格式：class_id x y w h
                    invalid_files.append(f"{filename}: 格式错误（{line}）")
                    continue
                try:
                    class_id = int(parts[0])
                    if class_id < 0 or class_id > 2:  # 超出3类的范围
                        invalid_files.append(f"{filename}: 无效类别索引 {class_id}")
                except ValueError:
                    invalid_files.append(f"{filename}: 类别索引不是整数（{parts[0]}）")

if invalid_files:
    print("发现无效标注：")
    for err in invalid_files:
        print(err)
else:
    print("所有标注文件的类别索引均有效（0-2）")