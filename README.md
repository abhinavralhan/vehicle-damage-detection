# Vehicle Damage Detection

YOLOv8-based detection and classification of vehicle damage types for automated vehicle inspection pipelines. Uses YOLOv8-nano for lightweight CPU inference.

## Features

- Detect and classify 5 damage types: scratch, dent, crack, broken glass, flat tire
- Lightweight YOLOv8-nano (~3.2M params, ~80ms on CPU)
- Two modes: pretrained COCO vehicle detection + fine-tuned damage detection
- Configurable confidence/NMS thresholds via YAML config
- Annotated output images with bounding boxes and labels
- Training scaffold for custom damage datasets

## Quick Start

```bash
# Create venv and install dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run detection on a single image
python src/detect.py --image samples/car1.jpg --output outputs/

# Run detection on a directory
python src/detect.py --image samples/ --output outputs/

# Display results in a window
python src/detect.py --image samples/car1.jpg --show
```

## Project Structure

```
vehicle-damage-detection/
├── configs/
│   └── default.yaml         # Model config, thresholds, class names
├── src/
│   ├── detect.py            # Main inference script
│   ├── model.py             # Model loading and configuration
│   ├── train.py             # Fine-tuning scaffold
│   └── utils.py             # Visualization helpers
├── samples/                 # Input images
├── outputs/                 # Annotated results
├── notebooks/
│   └── exploration.ipynb    # Quick exploration notebook
├── requirements.txt
└── README.md
```

## Two-Stage Approach

### Stage 1: Vehicle Detection (Baseline)

Out of the box, the project uses a pretrained COCO model to detect vehicles (cars, trucks, buses). This demonstrates the detection pipeline without requiring a custom dataset.

### Stage 2: Damage Detection (Fine-tuned)

After fine-tuning on a labeled damage dataset, the model detects specific damage types. To train:

```bash
# Prepare dataset in YOLO format (see src/train.py for structure)
python src/train.py --data path/to/data.yaml --epochs 100

# Update config to use trained weights
# Edit configs/default.yaml:
#   model:
#     custom_weights: runs/detect/train/weights/best.pt
```

### Dataset Format (YOLO)

```
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/    # class_id center_x center_y width height (normalized)
└── val/
    ├── images/
    └── labels/
```

## Configuration

All settings are in `configs/default.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.name` | `yolov8n.pt` | YOLOv8 variant |
| `model.input_size` | `640` | Input resolution |
| `detection.confidence_threshold` | `0.25` | Min confidence |
| `detection.iou_threshold` | `0.45` | NMS IoU threshold |
| `model.custom_weights` | `null` | Path to fine-tuned weights |

## Model Optimization

For deployment, export to optimized formats:

```python
from ultralytics import YOLO

model = YOLO("best.pt")
model.export(format="onnx", imgsz=640, simplify=True)    # Cross-platform
model.export(format="engine", imgsz=640, half=True)       # TensorRT (NVIDIA)
```
