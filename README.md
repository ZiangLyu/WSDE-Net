# WSDE-Net: Wavelet-Driven Semantic-Detail Enhanced Network for Fire Detection

This repository contains the implementation of **WSDE-Net**, a fire and smoke detection network built upon the Ultralytics YOLOv8 framework.

WSDE-Net combines wavelet-based feature extraction, multi-scale semantic-detail fusion, and a DBB-based detection head to improve feature representation for fire and smoke detection.

## Overview

The network integrates three components:

- **WDMFR:** Wavelet-based feature extraction that combines spatial features with wavelet-domain information.
- **MSSDI:** Multi-scale feature integration that brings together semantic information and spatial details.
- **MBE:** A DBB-based detection component that enhances feature representation through multiple convolutional branches.

The implementation retains the original class names of several underlying operators. The main components can be located as follows:

| Component | Relevant implementation |
| --- | --- |
| Wavelet feature extraction | `ultralytics/nn/Addmodules/WTConv.py` |
| Multi-scale feature fusion | `ultralytics/nn/Addmodules/ASFYOLO.py` |
| Semantic-detail integration | `ultralytics/nn/Addmodules/SDI.py` |
| DBB-based detection head | `ultralytics/nn/Addmodules/Detect_DBB.py` |
| Network architecture | `ultralytics/cfg/models/v8/yolov8.yaml` |
| Model construction and module registration | `ultralytics/nn/tasks.py` |

The architecture configuration uses `C2f_WTConv`, `Zoom_cat`, `SDI`, `ScalSeq`, `Add`, and `Detect_DBB`.

## Installation

Run the following commands from the repository root:

```bash
pip install -e .
pip install PyWavelets einops timm
```

Install a compatible PyTorch and torchvision pair for your CUDA environment.

The current source also imports additional experimental modules that depend on `mmcv.ops`. A compatible MMCV installation with compiled operators is therefore required while these imports remain enabled.

Some experimental modules use `pytorch_wavelets`:

```bash
pip install pytorch_wavelets
```

Use the local editable installation to ensure that training and inference load the modified implementation in this repository.

## Dataset Preparation

The experiments involve the **FSD** and **Fire-8** datasets.

Prepare images and annotations in YOLO detection format. Each annotation row should contain:

```text
class_id x_center y_center width height
```

Bounding box coordinates must be normalized to the range `[0, 1]`.

Create or update a dataset YAML file with the dataset location, split paths, and class names.

For example, an FSD configuration can be written as:

```yaml
path: /absolute/path/to/FSD

train: train/images
val: valid/images
test: test/images

nc: 2
names:
  0: smoke
  1: fire
```

The supplied `wheat.yaml` currently follows the Fire-8 class convention:

```yaml
path: /absolute/path/to/Fire-8

train: train/images
val: valid/images
test: test/images

nc: 3
names:
  0: fire
  1: default
  2: smoke
```

Adjust the split paths to match your downloaded dataset. Keep class IDs consistent with the annotations and the model being evaluated.

## Training

The following example constructs the modified nano-scale architecture and starts training:

```python
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("ultralytics/cfg/models/v8/yolov8n.yaml")

    model.train(
        data="wheat.yaml",
        imgsz=640,
        epochs=200,
        batch=8,
        optimizer="SGD",
        device=0,
        workers=0,
        project="runs/train",
        name="wsde_net",
    )
```

The model loader resolves `yolov8n.yaml` to the shared `yolov8.yaml` configuration and selects the nano scale.

The settings above illustrate usage. Use the dataset split, initialization, hyperparameters, and random seeds specified in the paper when reproducing its results.

The supplied `mymytrain.py` loads an existing checkpoint. Update its checkpoint and dataset paths before using it.

## Evaluation

Evaluate a trained checkpoint on the test split:

```python
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/train/wsde_net/weights/best.pt")

    metrics = model.val(
        data="wheat.yaml",
        split="test",
        imgsz=640,
        batch=16,
        device=0,
        project="runs/val",
        name="wsde_net",
    )

    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
```

Use `split="val"` to evaluate the validation set.

## Prediction

Run detection on an image, directory, or video:

```python
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/train/wsde_net/weights/best.pt")

    model.predict(
        source="/path/to/images_or_video",
        imgsz=640,
        conf=0.25,
        device=0,
        save=True,
        project="runs/predict",
        name="wsde_net",
    )
```

## Cross-Dataset Evaluation

Cross-dataset evaluation scripts are provided in `cross_domain_eval/scripts/`.

| Direction | Label mapping script | Evaluation script |
| --- | --- | --- |
| FSD → Fire-8 | `remap_fire8_to_fsd.py` | `eval_fsd_to_fire8.py` |
| Fire-8 → FSD | `remap_fire8.py` | `eval_fire8_to_fsd.py` |

The two datasets use different class IDs:

| Category | FSD | Fire-8 |
| --- | --- | --- |
| Smoke | 0 | 2 |
| Fire | 1 | 0 |
| Default | — | 1 |

Before evaluation:

1. Prepare the target dataset with labels mapped to the source model's class convention.
2. Update the dataset paths in the mapping scripts and evaluation YAML files.
3. Update `WEIGHTS`, `DATA`, and `PROJECT` in the evaluation script.
4. Run the corresponding evaluation script.

```bash
python cross_domain_eval/scripts/eval_fsd_to_fire8.py
python cross_domain_eval/scripts/eval_fire8_to_fsd.py
```

These scripts evaluate source-trained checkpoints on the target dataset without fine-tuning.

## Model Weights

The supplied `weights/` directory contains the YOLOv8 initialization checkpoints `yolov8n.pt` and `yolov8s.pt`.

Trained WSDE-Net checkpoints are not included in the current source package. Evaluation and prediction require a checkpoint trained with the corresponding architecture.

## Reproducibility Notes

- Replace machine-specific paths in the supplied scripts before running them.
- Keep dataset splits and class mappings consistent across experiments.
- Use the same model scale and initialization as the experiment being reproduced.
- Record random seeds and report results across multiple runs where required.
- For speed comparisons, keep hardware, input size, batch size, numerical precision, and warm-up settings consistent.
- Distinguish model inference time from preprocessing, postprocessing, and total execution time.

## Acknowledgements

This implementation builds upon Ultralytics YOLOv8 and incorporates wavelet convolution, multi-scale feature fusion, semantic-detail integration, and Diverse Branch Block components.

We thank the authors and maintainers of the underlying open-source projects.

## License

See [LICENSE](LICENSE) for the license included with this repository. Retain the license notices and attribution accompanying the underlying source code.
