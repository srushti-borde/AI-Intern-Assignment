"""COCO-backed PyTorch Dataset with OpenCV geometry-aware preprocessing."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from src.coco_utils import load_coco
from src.preprocessing import transform_image_and_boxes


class COCODetectionCropDataset(Dataset):
    """Return one object crop and category label per COCO bounding-box annotation."""
    def __init__(self, annotation_file: str, image_dir: str, image_size: int = 128,
                 augment: bool = False, indices: list[int] | None = None):
        self.annotation_file = Path(annotation_file)
        self.image_dir = Path(image_dir)
        self.image_size = image_size
        self.augment = augment
        coco = load_coco(self.annotation_file)
        self.images = {img["id"]: img for img in coco["images"]}
        self.category_ids = sorted(cat["id"] for cat in coco["categories"])
        self.label_map = {category_id: index for index, category_id in enumerate(self.category_ids)}
        self.samples = [ann for ann in coco["annotations"] if ann.get("image_id") in self.images
                        and ann.get("category_id") in self.label_map]
        if indices is not None:
            self.samples = [self.samples[i] for i in indices]
        if not self.samples:
            raise ValueError("No usable bounding-box annotations found in COCO JSON")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        ann = self.samples[index]
        image_info = self.images[ann["image_id"]]
        path = self.image_dir / image_info["file_name"]
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        boxes = np.asarray([ann["bbox"]], dtype=np.float32)
        processed, boxes = transform_image_and_boxes(image, boxes, self.image_size, self.augment)
        x, y, w, h = boxes[0]
        x1, y1 = int(np.floor(x)), int(np.floor(y))
        x2, y2 = int(np.ceil(x + w)), int(np.ceil(y + h))
        crop = processed[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
        crop = cv2.resize(crop, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(crop.transpose(2, 0, 1).copy()).float()
        label = self.label_map[ann["category_id"]]
        return tensor, torch.tensor(label, dtype=torch.long)
