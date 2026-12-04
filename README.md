# AI-Powered Automated Dataset Curation, Vision Training & RAG Auditor

A modular implementation of the three phases in the Augle AI Intern Assignment:

1. **Collection and zero-shot annotation** with Playwright, Grounding DINO, COCO JSON, and OpenCV.
2. **Custom PyTorch training** using a COCO-backed Dataset, a CNN built from scratch, a manual training loop, custom loss, learning-rate scheduling, early stopping, and TensorBoard.
3. **RAG data auditor** that indexes COCO annotations and training metrics, retrieves evidence, and exposes Python analysis tools for small boxes and class imbalance.

> The repository contains working code and setup scaffolding. The first annotation run downloads the Grounding DINO model weights; the first scrape requires internet access. Model quality depends on the images and labels collected. Review auto-labels before treating them as ground truth.

## Project structure

```text
ai_intern_assignment/
├── config.yaml
├── requirements.txt
├── README.md
├── collect_and_annotate.py
├── dataset.py
├── train.py
├── llm_auditor.py
├── validate_coco.py
├── src/
│   ├── __init__.py
│   ├── coco_utils.py
│   ├── preprocessing.py
│   └── model.py
├── data/
│   ├── images/
│   └── annotations/
├── outputs/
├── logs/
└── tests/
```

## 1. Windows setup (VS Code / PowerShell)

Use Python 3.10 or 3.11 for the broadest compatibility with the pinned ML packages.

```powershell
cd path\to\ai_intern_assignment
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
playwright install chromium
```

If PowerShell blocks activation, run commands through the environment directly:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m playwright install chromium
```

For a CUDA-enabled PyTorch installation, follow the official PyTorch selector and install the matching `torch` and `torchvision` builds, then install the remaining requirements. CPU mode is supported but slower.

## 2. Phase 1 — collect images and annotate

The default target is **industrial robotic arms**. The collector uses Playwright to browse Wikimedia Commons search results and download original file images. Wikimedia Commons content is community-contributed; check each file's license/attribution before redistribution.

```powershell
python collect_and_annotate.py --mode collect --query "industrial robotic arm" --target 150
```

Run Grounding DINO zero-shot annotation on the downloaded images:

```powershell
python collect_and_annotate.py --mode annotate --query "industrial robotic arm" --threshold 0.30
```

Or run both steps:

```powershell
python collect_and_annotate.py --mode all --query "industrial robotic arm" --target 150
```

The output is `data/annotations/instances_default.json` in COCO format. Validate it:

```powershell
python validate_coco.py --json data/annotations/instances_default.json --images data/images
```

The annotation model is `IDEA-Research/grounding-dino-tiny` through Hugging Face Transformers. It is downloaded on first use. The prompt is configurable with `--query`. Grounding DINO creates bounding boxes; this implementation does not generate segmentation masks.

## 3. Phase 2 — train custom CNN

The Dataset reads COCO JSON and creates object crops from bounding boxes. OpenCV preprocessing resizes, normalizes, and applies optional affine augmentation. Bounding boxes are transformed with the same affine matrix before the crop is extracted.

```powershell
python train.py --epochs 20 --batch-size 16 --image-size 128
```

TensorBoard logs are written to `outputs/tensorboard`:

```powershell
tensorboard --logdir outputs/tensorboard
```

Open the displayed local TensorBoard URL in a browser. The best model is saved to `outputs/best_model.pt`; epoch history is written to `logs/training_metrics.json`.

**Training note:** This is an object-crop classification baseline, not a full object detector. It learns to classify the COCO category of each annotated crop. A proper detection benchmark would require a detection head and metrics such as mAP; the assignment's custom CNN and COCO DataLoader requirements are demonstrated here without relying on a pretrained ResNet backbone.

## 4. Phase 3 — RAG data auditor

Build the local index and start the interactive auditor:

```powershell
python llm_auditor.py --build-index
python llm_auditor.py --interactive
```

Example questions:

- `Which categories are most common?`
- `Find suspiciously small bounding boxes.`
- `Is the dataset class-imbalanced?`
- `Summarize the latest training metrics.`

Two deterministic Python tool-call scenarios are built in:

1. `small_boxes` — calculates normalized box areas and reports suspiciously small boxes.
2. `class_imbalance` — computes category counts and imbalance ratio.

The local RAG mode uses TF-IDF retrieval and works without an API key. To enable generated answers with an OpenAI-compatible API, set `OPENAI_API_KEY` and `OPENAI_MODEL` in your environment; the auditor will use retrieved evidence and explicit tool outputs. Never commit API keys.

## 5. Reproducibility and troubleshooting

- Set `seed` in `config.yaml` or pass `--seed` to `train.py`.
- Keep the COCO JSON and image folder together when moving the dataset.
- If collection returns fewer than 150 images, rerun the collector; Commons search results and network availability vary.
- If Grounding DINO returns no boxes, try a broader prompt (for example `robot`) or lower `--threshold` slightly. Manually inspect annotations.
- If GPU memory is limited, reduce `--batch-size` to 4 or 8.
- If `cv2` fails to import, reinstall `opencv-python-headless` in the active virtual environment.
- TensorBoard is optional for training; the training loop still writes metrics JSON.

## 6. Deliverables mapped to the assignment

| Assignment deliverable | Project file |
|---|---|
| Playwright scraper + zero-shot annotations | `collect_and_annotate.py` |
| Custom COCO Dataset + OpenCV preprocessing | `dataset.py`, `src/preprocessing.py`, `src/coco_utils.py` |
| Custom CNN + training loop + scheduler + early stopping + tracking | `src/model.py`, `train.py` |
| RAG pipeline + Python tool calling + demo queries | `llm_auditor.py` |
| Exact dependency pins | `requirements.txt` |
| Setup, architecture, sample commands | `README.md` |

## 7. Suggested end-to-end demo

1. Collect 150+ images and show the collector summary.
2. Annotate them and show `instances_default.json` plus validation output.
3. Train for several epochs and open TensorBoard to show loss curves.
4. Ask the auditor for class imbalance, then ask it to find tiny boxes. Show the evidence and computed tool results.

## License and responsible use

This is an educational assignment starter. Respect Wikimedia Commons file licenses, source-site terms, rate limits, and attribution requirements. Do not scrape private or access-controlled content. Review generated labels before using them in consequential applications.
