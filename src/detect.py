"""
Main inference script for vehicle damage detection.

Usage:
    python src/detect.py --image samples/car1.jpg --output outputs/
    python src/detect.py --image samples/ --output outputs/
    python src/detect.py --image samples/car1.jpg --config configs/default.yaml
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import load_config, load_model, get_class_names
from src.utils import draw_detections, save_output, print_detection_summary
import cv2


def parse_args():
    parser = argparse.ArgumentParser(description="Vehicle Damage Detection with YOLOv8")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to input image or directory of images")
    parser.add_argument("--output", type=str, default="outputs/",
                        help="Path to output directory")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config YAML file")
    parser.add_argument("--show", action="store_true",
                        help="Display results in a window")
    return parser.parse_args()


def detect_single_image(image_path: str, model, config: dict, class_names: dict) -> tuple:
    det_config = config["detection"]

    results = model(
        image_path,
        conf=det_config["confidence_threshold"],
        iou=det_config["iou_threshold"],
        max_det=det_config["max_detections"],
        imgsz=config["model"]["input_size"],
        verbose=False,
    )

    result = results[0]
    image = cv2.imread(image_path)

    boxes = result.boxes.xyxy.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()

    # If using COCO model, filter to vehicle classes only
    custom_weights = config["model"].get("custom_weights")
    if not custom_weights or not Path(custom_weights).exists():
        vehicle_cls = config.get("vehicle_classes", [2, 5, 7])
        mask = [int(c) in vehicle_cls for c in class_ids]
        boxes = boxes[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

    colors = config.get("colors", {})

    annotated = draw_detections(
        image, boxes, class_ids, confidences, class_names,
        colors=colors,
        line_width=config["output"]["line_width"],
        font_scale=config["output"]["font_scale"],
    )

    return annotated, boxes, class_ids, confidences


def main():
    args = parse_args()

    config = load_config(args.config)
    model = load_model(config)
    class_names = get_class_names(config, model)

    image_path = Path(args.image)
    if image_path.is_dir():
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        image_paths = sorted([
            p for p in image_path.iterdir()
            if p.suffix.lower() in extensions
        ])
    else:
        image_paths = [image_path]

    if not image_paths:
        print(f"No images found at: {args.image}")
        sys.exit(1)

    print(f"\nProcessing {len(image_paths)} image(s)...\n")

    for img_path in image_paths:
        print(f"Image: {img_path.name}")

        annotated, boxes, class_ids, confidences = detect_single_image(
            str(img_path), model, config, class_names
        )

        print_detection_summary(class_ids, confidences, class_names)

        if config["output"]["save_annotated"]:
            saved = save_output(annotated, args.output, img_path.name)
            print(f"  Saved: {saved}")

        if args.show:
            cv2.imshow(f"Detection: {img_path.name}", annotated)
            cv2.waitKey(0)

    if args.show:
        cv2.destroyAllWindows()

    print(f"\nDone. Results saved to: {args.output}")


if __name__ == "__main__":
    main()
