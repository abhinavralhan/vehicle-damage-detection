"""Visualization and utility functions for vehicle damage detection."""

import cv2
import numpy as np
from pathlib import Path


def draw_detections(
    image: np.ndarray,
    boxes: np.ndarray,
    class_ids: np.ndarray,
    confidences: np.ndarray,
    class_names: dict,
    colors: dict = None,
    line_width: int = 2,
    font_scale: float = 0.6,
) -> np.ndarray:
    annotated = image.copy()

    default_colors = [
        (0, 255, 255), (0, 165, 255), (0, 0, 255),
        (255, 0, 0), (255, 0, 255), (0, 255, 0),
    ]

    for i, (box, cls_id, conf) in enumerate(zip(boxes, class_ids, confidences)):
        x1, y1, x2, y2 = map(int, box)
        cls_name = class_names.get(int(cls_id), f"class_{int(cls_id)}")

        if colors and cls_name in colors:
            color = tuple(colors[cls_name])
        else:
            color = default_colors[int(cls_id) % len(default_colors)]

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_width)

        label = f"{cls_name} {conf:.2f}"
        (label_w, label_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        cv2.rectangle(
            annotated, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1
        )
        cv2.putText(
            annotated, label, (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1,
        )

    return annotated


def save_output(image: np.ndarray, output_path: str, filename: str) -> str:
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(filename).stem
    ext = Path(filename).suffix or ".jpg"
    save_path = output_dir / f"detected_{stem}{ext}"

    cv2.imwrite(str(save_path), image)
    return str(save_path)


def print_detection_summary(
    class_ids: np.ndarray,
    confidences: np.ndarray,
    class_names: dict,
) -> None:
    if len(class_ids) == 0:
        print("  No detections found.")
        return

    print(f"  Found {len(class_ids)} detection(s):")
    for cls_id, conf in zip(class_ids, confidences):
        name = class_names.get(int(cls_id), f"class_{int(cls_id)}")
        print(f"    - {name}: {conf:.3f}")
