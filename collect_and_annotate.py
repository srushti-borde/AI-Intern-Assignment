"""Playwright image collection and Grounding DINO zero-shot COCO annotation."""
from __future__ import annotations
import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import quote
import requests
from PIL import Image
from io import BytesIO
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "data" / "images"
ANNOTATION_PATH = ROOT / "data" / "annotations" / "instances_default.json"
USER_AGENT = "EducationalDatasetCollector/1.0 (student project; Wikimedia Commons)"


def collect_images(query: str, target: int = 150) -> int:
    """Use Playwright to browse Commons MediaSearch and download image originals."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError("Install Playwright and run: playwright install chromium") from exc
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(IMAGE_DIR.glob("*.jpg")) + list(IMAGE_DIR.glob("*.png")) + list(IMAGE_DIR.glob("*.webp"))
    seen = {p.name for p in existing}
    saved = len(existing)
    search_url = "https://commons.wikimedia.org/w/index.php?search=" + quote(query) + "&title=Special:MediaSearch&type=image"
    headers = {"User-Agent": USER_AGENT}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.goto(search_url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(2500)
        file_urls: set[str] = set()
        for _ in range(12):
            links = page.locator('a[href*="/wiki/File:"]').evaluate_all("els => els.map(a => a.href)")
            file_urls.update(url.split("#")[0] for url in links if "/wiki/File:" in url)
            if len(file_urls) >= target * 2:
                break
            page.mouse.wheel(0, 1800)
            page.wait_for_timeout(1000)
        browser.close()

    session = requests.Session()
    session.headers.update(headers)
    for file_url in tqdm(list(file_urls), desc="Downloading Commons images"):
        if saved >= target:
            break
        try:
            response = session.get(file_url, timeout=25)
            response.raise_for_status()
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(response.text, "html.parser")
            meta = soup.find("meta", property="og:image")
            if not meta or not meta.get("content"):
                continue
            image_response = session.get(meta["content"], timeout=30)
            image_response.raise_for_status()
            image = Image.open(BytesIO(image_response.content)).convert("RGB")
            if image.width < 400 or image.height < 300:
                continue
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", file_url.rsplit("/", 1)[-1])[:70]
            filename = f"commons_{slug}_{saved:04d}.jpg"
            if filename in seen:
                continue
            image.save(IMAGE_DIR / filename, quality=94)
            seen.add(filename)
            saved += 1
            time.sleep(0.15)
        except Exception as exc:
            print(f"Skipped {file_url}: {exc}")
    print(f"Collected {saved} images in {IMAGE_DIR}")
    print("Check each Commons file page for license and attribution before redistribution.")
    return saved


def annotate_images(query: str, threshold: float = 0.30, text_threshold: float = 0.25) -> None:
    """Run the Hugging Face Grounding DINO zero-shot object detection pipeline."""
    try:
        import torch
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt before annotation") from exc
    files = sorted([*IMAGE_DIR.glob("*.jpg"), *IMAGE_DIR.glob("*.jpeg"), *IMAGE_DIR.glob("*.png"), *IMAGE_DIR.glob("*.webp")])
    if not files:
        raise RuntimeError(f"No images found in {IMAGE_DIR}. Run collection first.")
    detector = pipeline(
        task="zero-shot-object-detection", model="IDEA-Research/grounding-dino-tiny",
        device=0 if torch.cuda.is_available() else -1
    )
    images, annotations = [], []
    category_names: dict[str, int] = {}
    ann_id = 1
    for image_id, path in enumerate(tqdm(files, desc="Grounding DINO annotation"), start=1):
        try:
            with Image.open(path) as im:
                width, height = im.size
                rgb = im.convert("RGB")
            predictions = detector(rgb, candidate_labels=[query], threshold=threshold, text_threshold=text_threshold)
            images.append({"id": image_id, "file_name": path.name, "width": width, "height": height})
            for pred in predictions:
                label = str(pred.get("label", query)).strip().lower()
                if label not in category_names:
                    category_names[label] = len(category_names) + 1
                box = pred["box"]
                x1 = max(0.0, min(float(box["xmin"]), width - 1))
                y1 = max(0.0, min(float(box["ymin"]), height - 1))
                x2 = max(x1 + 1.0, min(float(box["xmax"]), width))
                y2 = max(y1 + 1.0, min(float(box["ymax"]), height))
                bw, bh = x2 - x1, y2 - y1
                annotations.append({
                    "id": ann_id, "image_id": image_id, "category_id": category_names[label],
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2), "iscrowd": 0,
                    "score": round(float(pred.get("score", 0.0)), 4)
                })
                ann_id += 1
        except Exception as exc:
            print(f"Could not annotate {path.name}: {exc}")
    coco = {
        "info": {"description": "Grounding DINO zero-shot annotations", "version": "1.0"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": cid, "name": name, "supercategory": "object"} for name, cid in category_names.items()]
    }
    ANNOTATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    ANNOTATION_PATH.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    print(f"Saved {len(images)} images and {len(annotations)} boxes to {ANNOTATION_PATH}")
    print("Note: Grounding DINO produces bounding boxes, not segmentation masks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["collect", "annotate", "all"], default="all")
    parser.add_argument("--query", default="industrial robotic arm")
    parser.add_argument("--target", type=int, default=150)
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    args = parser.parse_args()
    if args.mode in ("collect", "all"):
        collect_images(args.query, args.target)
    if args.mode in ("annotate", "all"):
        annotate_images(args.query, args.threshold, args.text_threshold)


if __name__ == "__main__":
    main()
