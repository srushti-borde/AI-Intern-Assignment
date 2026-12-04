"""RAG dataset auditor with deterministic Python tools and optional LLM synthesis."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from collections import Counter
from typing import Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ANN_PATH = Path("data/annotations/instances_default.json")
METRICS_PATH = Path("logs/training_metrics.json")
INDEX_PATH = Path("outputs/auditor_index.json")


def load_sources():
    docs: list[dict[str, Any]] = []
    if ANN_PATH.exists():
        coco = json.loads(ANN_PATH.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
        docs.append({"text": f"Dataset summary: {len(coco.get('images', []))} images, {len(coco.get('annotations', []))} annotations, categories {cats}.", "kind": "summary"})
        for ann in coco.get("annotations", []):
            x, y, w, h = ann.get("bbox", [0, 0, 0, 0])
            docs.append({"text": f"Annotation {ann.get('id')}: image_id={ann.get('image_id')}, category={cats.get(ann.get('category_id'), 'unknown')}, bbox xywh=({x},{y},{w},{h}), area={ann.get('area', w*h)}, score={ann.get('score', 'not recorded')}.", "kind": "annotation"})
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        for row in metrics:
            docs.append({"text": "Training metrics " + json.dumps(row, sort_keys=True), "kind": "metric"})
    return docs


def build_index():
    docs = load_sources()
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(docs, indent=2), encoding="utf-8")
    print(f"Indexed {len(docs)} evidence chunks at {INDEX_PATH}")


def retrieve(question: str, top_k: int = 5):
    docs = json.loads(INDEX_PATH.read_text(encoding="utf-8")) if INDEX_PATH.exists() else load_sources()
    if not docs:
        return []
    corpus = [d["text"] for d in docs]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(corpus + [question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    chosen = scores.argsort()[::-1][:top_k]
    return [{**docs[i], "similarity": float(scores[i])} for i in chosen if scores[i] > 0]


def small_boxes(threshold: float = 0.005):
    """Tool: find annotations whose bbox area / image area is below threshold."""
    if not ANN_PATH.exists(): return {"error": f"Missing {ANN_PATH}; annotate a dataset first."}
    coco = json.loads(ANN_PATH.read_text(encoding="utf-8"))
    image_map = {i["id"]: i for i in coco.get("images", [])}
    categories = {c["id"]: c["name"] for c in coco.get("categories", [])}
    flagged = []
    for ann in coco.get("annotations", []):
        image = image_map.get(ann.get("image_id"), {})
        image_area = max(1, image.get("width", 1) * image.get("height", 1))
        x, y, w, h = ann.get("bbox", [0, 0, 0, 0])
        ratio = (w * h) / image_area
        if ratio < threshold:
            flagged.append({"annotation_id": ann.get("id"), "category": categories.get(ann.get("category_id"), "unknown"), "area_ratio": round(ratio, 6), "bbox_area": round(w*h, 2)})
    return {"tool": "small_boxes", "threshold": threshold, "flagged_count": len(flagged), "examples": flagged[:20]}


def class_imbalance():
    """Tool: count annotations by category and calculate max/min ratio."""
    if not ANN_PATH.exists(): return {"error": f"Missing {ANN_PATH}; annotate a dataset first."}
    coco = json.loads(ANN_PATH.read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in coco.get("categories", [])}
    counts = Counter(names.get(a.get("category_id"), "unknown") for a in coco.get("annotations", []))
    nonzero = [v for v in counts.values() if v > 0]
    ratio = (max(nonzero) / min(nonzero)) if nonzero else 0.0
    return {"tool": "class_imbalance", "counts": dict(counts), "max_min_ratio": round(ratio, 3), "interpretation": "Potential imbalance" if ratio >= 3 else "No strong imbalance by this simple ratio"}


def answer(question: str):
    q = question.lower()
    evidence = retrieve(question)
    tool_result = None
    if any(term in q for term in ["small box", "tiny box", "suspicious box", "bounding box area"]):
        tool_result = small_boxes()
    elif any(term in q for term in ["imbalance", "class count", "category count", "most common"]):
        tool_result = class_imbalance()
    elif "metric" in q or "training" in q or "loss" in q:
        if METRICS_PATH.exists():
            rows = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            tool_result = {"tool": "training_metrics_summary", "epochs_recorded": len(rows), "latest": rows[-1] if rows else None}
        else:
            tool_result = {"note": "No training metrics found yet. Run train.py first."}
    if os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            client = OpenAI()
            context = "\n".join(d["text"] for d in evidence)
            prompt = f"Answer using only the evidence and tool output. State when information is unavailable.\nEvidence:\n{context}\nTool output:\n{json.dumps(tool_result)}"
            response = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[{"role": "system", "content": "You are a careful dataset quality auditor."},
                          {"role": "user", "content": question + "\n\n" + prompt}],
                temperature=0.1
            )
            return response.choices[0].message.content, evidence, tool_result
        except Exception as exc:
            print(f"LLM synthesis unavailable; using local evidence mode: {exc}")
    if tool_result is not None:
        response_text = "Computed Python tool result:\n" + json.dumps(tool_result, indent=2)
    elif evidence:
        response_text = "Retrieved evidence:\n" + "\n".join(f"- {d['text']}" for d in evidence)
    else:
        response_text = "No indexed evidence found. Add a COCO annotation file and/or training metrics, then rebuild the index."
    return response_text, evidence, tool_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--question", type=str)
    args = parser.parse_args()
    if args.build_index: build_index()
    if args.question:
        result, evidence, tool = answer(args.question)
        print(result)
        if evidence: print("\nEvidence chunks retrieved:", len(evidence))
        if tool: print("Tool call executed:", tool.get("tool", "analysis"))
    if args.interactive:
        if not INDEX_PATH.exists(): build_index()
        print("Dataset auditor ready. Type 'exit' to quit.")
        while True:
            question = input("\nAsk auditor> ").strip()
            if question.lower() in {"exit", "quit"}: break
            result, evidence, tool = answer(question)
            print(result)
            print(f"\nRetrieved chunks: {len(evidence)} | Tool invoked: {tool.get('tool') if tool else 'No'}")

if __name__ == "__main__":
    main()
