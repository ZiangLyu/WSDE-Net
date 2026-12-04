<div align="center">

# WSDE-Net

### Wavelet-Driven Semantic-Detail Enhanced Network for Fire Detection

Wavelet-based feature extraction · Multi-scale feature integration · DBB-based detection

</div>

---

<div align="center">

  <h2>🌷 Special Thanks to Lydia 🌷</h2>

  <img src="lydia.jpg" alt="For Lydia (Qianqian Li)" width="240">

  <h3>💛 To my dear senior labmate, Lydia (Qianqian Li) 💛</h3>

  <p>
    Thank you for your guidance, kindness, and encouragement.<br>
    I am grateful to have you by my side throughout this research journey.
  </p>

  <p><em>✨ May your days be as bright and warm as the kindness you share. ✨</em></p>

</div>


## Overview

This repository contains the implementation of **WSDE-Net: Wavelet-Driven Semantic-Detail Enhanced Network for Fire Detection**.

Built upon the Ultralytics YOLOv8 framework, WSDE-Net combines wavelet-based feature extraction, multi-scale semantic-detail integration, and a DBB-based detection head for fire and smoke detection.

The method comprises three components:

| Component | Purpose |
| :--- | :--- |
| **WDMFR** | Combines spatial features with wavelet-domain information to enhance feature representation. |
| **MSSDI** | Integrates multi-scale semantic information and spatial details. |
| **MBE** | Enhances detection features through a DBB-based multi-branch structure. |

The code retains the implementation names of the underlying operators, including `C2f_WTConv`, `Zoom_cat`, `SDI`, `ScalSeq`, `Add`, and `Detect_DBB`.

## Contents

- [Installation](#installation)
- [Core Implementation](#core-implementation)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Prediction](#prediction)
- [Cross-Dataset Evaluation](#cross-dataset-evaluation)
- [Model Weights](#model-weights)
- [Reproducibility](#reproducibility)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Installation

### 1. Prepare the environment

Install a compatible version of **PyTorch** and **torchvision** for your hardware and CUDA environment.

### 2. Install the local implementation

Run the following commands from the repository root:

```bash
pip install -e .
pip install PyWavelets einops timm
```

The editable installation ensures that Python loads the modified implementation in this repository.

### 3. Install additional module dependencies

The current source imports experimental modules that use `mmcv.ops`. A compatible **MMCV installation with compiled operators** is required while these imports remain enabled. Its build must match your PyTorch and CUDA environment.

Additional wavelet modules use:

```bash
pip install pytorch_wavelets
```

> The existing `pyproject.toml` does not declare every dependency used by the custom modules. Install these additional dependencies before loading the model.

## Core Implementation

| File | Description |
| :--- | :--- |
| `ultralytics/cfg/models/v8/yolov8.yaml` | Main network architecture configuration. |
| `ultralytics/nn/Addmodules/WTConv.py` | Wavelet convolution and associated feature extraction blocks. |
| `ultralytics/nn/Addmodules/ASFYOLO.py` | Multi-scale feature alignment and fusion operators. |
| `ultralytics/nn/Addmodules/SDI.py` | Semantic-detail integration operator. |
| `ultralytics/nn/Addmodules/Detect_DBB.py` | DBB-based detection head and associated components. |
| `ultralytics/nn/tasks.py` | Model construction and custom module registration. |
| `wheat.yaml` | Dataset configuration, currently using the Fire-8 class convention. |
| `cross_domain_eval/scripts/` | Label mapping and cross-dataset evaluation scripts. |

The repository also includes training, validation, prediction, and data preparation scripts. Some contain local paths from the development environment; update these paths before use.

## Dataset Preparation

The experiments involve the **FSD** and **Fire-8** datasets.

Prepare the images and annotations in YOLO detection format. Each annotation row must contain:

```text
class_id x_center y_center width height
```

The bounding box coordinates must be normalized to `[0, 1]`.

### FSD configuration

Create a dataset configuration file such as `fsd.yaml`:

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

### Fire-8 configuration

Update `wheat.yaml` to match your dataset location:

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

The Fire-8 configuration retains the `default` class index used by the supplied scripts.

> Adjust the split paths to match your dataset directories. Keep the class IDs consistent with the annotations, training configuration, and evaluation checkpoint.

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

To train on FSD, replace `wheat.yaml` with your FSD configuration file.

The settings above demonstrate the training interface. For paper reproduction, use the corresponding dataset split, model scale, initialization, hyperparameters, and random seeds.

### Existing training script

The supplied `mymytrain.py` initializes training from an existing checkpoint. Before running it, update:

- The checkpoint path.
- The dataset configuration path.
- The training settings and output directory.

```bash
python mymytrain.py
```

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

The dataset configuration must follow the same class convention as the checkpoint.

## Prediction

Run detection on an image, an image directory, or a video:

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

Replace `source` with your input path. Visualized predictions are saved to the selected output directory.

## Cross-Dataset Evaluation

The repository provides scripts for evaluating a source-trained model on a target dataset **without fine-tuning**.

### Evaluation directions

| Direction | Label mapping script | Evaluation script |
| :--- | :--- | :--- |
| **FSD → Fire-8** | `remap_fire8_to_fsd.py` | `eval_fsd_to_fire8.py` |
| **Fire-8 → FSD** | `remap_fire8.py` | `eval_fire8_to_fsd.py` |

All scripts are located in `cross_domain_eval/scripts/`.

### Class alignment

FSD and Fire-8 use different class IDs:

| Category | FSD class ID | Fire-8 class ID |
| :--- | :---: | :---: |
| Smoke | 0 | 2 |
| Fire | 1 | 0 |
| Default | — | 1 |

Target annotations must be mapped to the class convention of the source-trained model.

For **FSD → Fire-8**, the supplied mapping script converts Fire-8 smoke and fire annotations to FSD IDs and removes `default` annotations.

For **Fire-8 → FSD**, the supplied mapping script converts FSD annotations to the corresponding Fire-8 IDs.

### Procedure

1. Update the source and output paths in the appropriate label mapping script.
2. Run the mapping script and prepare the target evaluation images.
3. Update the target dataset YAML file.
4. Set `WEIGHTS`, `DATA`, and `PROJECT` in the evaluation script.
5. Run the corresponding evaluation command.

**FSD → Fire-8:**

```bash
python cross_domain_eval/scripts/eval_fsd_to_fire8.py
```

**Fire-8 → FSD:**

```bash
python cross_domain_eval/scripts/eval_fire8_to_fsd.py
```

Use the source-trained checkpoint directly during evaluation.

## Model Weights

The supplied source package includes the following YOLOv8 initialization checkpoints:

- `weights/yolov8n.pt`
- `weights/yolov8s.pt`

Trained WSDE-Net checkpoints are not included in the current source package.

Evaluation and prediction require a checkpoint trained with the corresponding modified architecture. Keep the local custom module implementations available when loading these checkpoints.

## Reproducibility

For consistent experiments:

- Use the dataset splits and training settings specified in the paper.
- Keep model scale, initialization, image size, and class mappings consistent.
- Record random seeds and aggregate multiple runs where required.
- Use the same checkpoint selection protocol across methods.
- Separate validation-based model selection from final test evaluation.

For efficiency measurements, report the hardware, input size, batch size, numerical precision, and warm-up procedure. Distinguish model inference time from preprocessing, postprocessing, and total execution time.

## Acknowledgements

This repository builds upon **Ultralytics YOLOv8** and incorporates components from wavelet convolution, multi-scale feature fusion, semantic-detail integration, and Diverse Branch Block implementations.

We thank the authors and maintainers of the underlying open-source projects for making their work available.

## License

Please refer to [LICENSE](LICENSE) for the license included with this repository.

Retain the license notices and attribution accompanying the underlying source code.

---

<div align="center">

Made with dedication to research, and gratitude to those who make the journey brighter. 💛

</div>
