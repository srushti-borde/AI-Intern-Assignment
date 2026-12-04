"""COCO JSON helpers and validation utilities."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any


def load_coco(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    for key in ("images", "annotations", "categories"):
        if key not in data or not isinstance(data[key], list):
            raise ValueError(f"COCO JSON must contain a list named '{key}'")
    return data


def validate_coco(data: dict[str, Any], image_dir: str | Path | None = None) -> list[str]:
    errors: list[str] = []
    image_ids = {item.get("id") for item in data.get("images", [])}
    category_ids = {item.get("id") for item in data.get("categories", [])}
    if len(image_ids) != len(data.get("images", [])):
        errors.append("Image IDs are not unique")
    if len(category_ids) != len(data.get("categories", [])):
        errors.append("Category IDs are not unique")
    for image in data.get("images", []):
        if not image.get("file_name") or image.get("width", 0) <= 0 or image.get("height", 0) <= 0:
            errors.append(f"Invalid image record: {image}")
        if image_dir is not None and not (Path(image_dir) / image.get("file_name", "")).is_file():
            errors.append(f"Missing image file: {image.get('file_name')}")
    for ann in data.get("annotations", []):
        bbox = ann.get("bbox", [])
        if ann.get("image_id") not in image_ids:
            errors.append(f"Annotation {ann.get('id')} references unknown image_id")
        if ann.get("category_id") not in category_ids:
            errors.append(f"Annotation {ann.get('id')} references unknown category_id")
        if len(bbox) != 4 or any(not isinstance(v, (int, float)) for v in bbox):
            errors.append(f"Annotation {ann.get('id')} has invalid bbox")
            continue
        x, y, w, h = bbox
        if w <= 0 or h <= 0:
            errors.append(f"Annotation {ann.get('id')} has non-positive bbox dimensions")
        if ann.get("area", w * h) < 0:
            errors.append(f"Annotation {ann.get('id')} has negative area")
    return errors
