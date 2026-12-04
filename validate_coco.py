"""Validate required COCO fields and referenced image files."""
import argparse
from src.coco_utils import load_coco, validate_coco


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default="data/annotations/instances_default.json")
    parser.add_argument("--images", default="data/images")
    args = parser.parse_args()
    data = load_coco(args.json)
    errors = validate_coco(data, args.images)
    print(f"Images: {len(data['images'])} | Annotations: {len(data['annotations'])} | Categories: {len(data['categories'])}")
    if errors:
        print(f"Validation failed with {len(errors)} issue(s):")
        for error in errors[:50]: print(" -", error)
        raise SystemExit(1)
    print("COCO structure and image references are valid.")

if __name__ == "__main__":
    main()
