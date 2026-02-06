"""
Training scaffold for fine-tuning YOLOv8 on vehicle damage dataset.

Prerequisites:
    - A labeled dataset in YOLO format (images + label .txt files)
    - A data.yaml pointing to train/val splits

Dataset structure:
    dataset/
    ├── data.yaml
    ├── train/
    │   ├── images/
    │   │   ├── img001.jpg
    │   │   └── ...
    │   └── labels/
    │       ├── img001.txt
    │       └── ...
    └── val/
        ├── images/
        └── labels/

Label format (YOLO): class_id center_x center_y width height (normalized 0-1)
    Example: 0 0.45 0.32 0.12 0.08   (scratch at center 45%, 32%, size 12%x8%)

Usage:
    python src/train.py --data path/to/data.yaml --epochs 100
    python src/train.py --data path/to/data.yaml --epochs 50 --batch 8 --device cpu
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ultralytics import YOLO
from src.model import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 for damage detection")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to dataset YAML file")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device: 'cpu', '0' for GPU 0, '0,1' for multi-GPU")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config YAML")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    model = YOLO(config["model"]["name"])

    print("=" * 60)
    print("Vehicle Damage Detection -- Fine-tuning")
    print("=" * 60)
    print(f"Base model:  {config['model']['name']}")
    print(f"Dataset:     {args.data}")
    print(f"Epochs:      {args.epochs}")
    print(f"Batch size:  {args.batch}")
    print(f"Device:      {args.device}")
    print(f"Input size:  {config['model']['input_size']}")
    print("=" * 60)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=config["model"]["input_size"],
        device=args.device,
        patience=20,
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
    )

    best_path = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nTraining complete. Best model saved to: {best_path}")
    print(f"\nTo use for inference, update configs/default.yaml:")
    print(f"  model:")
    print(f"    custom_weights: {best_path}")


if __name__ == "__main__":
    main()
