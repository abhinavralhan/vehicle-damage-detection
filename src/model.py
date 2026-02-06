"""
Model loading and configuration for vehicle damage detection.

Supports two modes:
1. Pretrained COCO model -- detects vehicles (cars, trucks, buses) as a
   demonstration of the detection pipeline.
2. Custom fine-tuned model -- detects damage types (scratch, dent, crack,
   broken_glass, flat_tire) when trained on a labeled damage dataset.
"""

import yaml
from pathlib import Path
from ultralytics import YOLO


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def load_model(config: dict) -> YOLO:
    weights = config["model"].get("custom_weights")
    if weights and Path(weights).exists():
        model = YOLO(weights)
        print(f"Loaded custom damage model: {weights}")
    else:
        model_name = config["model"]["name"]
        model = YOLO(model_name)
        print(f"Loaded pretrained COCO model: {model_name}")
        print("Note: Using vehicle detection mode. Fine-tune for damage-specific detection.")

    return model


def get_class_names(config: dict, model: YOLO) -> dict:
    custom_weights = config["model"].get("custom_weights")
    if custom_weights and Path(custom_weights).exists():
        return config["damage_classes"]
    else:
        return model.names
