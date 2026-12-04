"""Manual PyTorch training loop for the custom object-crop CNN."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from dataset import COCODetectionCropDataset
from src.model import CustomCNN


class FocalCrossEntropy(nn.Module):
    """Focal-style multiclass loss to reduce domination by easy examples."""
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = nn.functional.cross_entropy(logits, targets, reduction="none")
        probabilities = torch.exp(-ce)
        return (((1.0 - probabilities) ** self.gamma) * ce).mean()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train(training)
    total_loss, total_correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / max(total, 1), total_correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", default="data/annotations/instances_default.json")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_train = COCODetectionCropDataset(args.annotations, args.images, args.image_size, augment=True)
    full_eval = COCODetectionCropDataset(args.annotations, args.images, args.image_size, augment=False)
    if len(full_train) < 2:
        raise RuntimeError("At least two annotated objects are required for train/validation split")
    indices = np.random.permutation(len(full_train)).tolist()
    split = max(1, int(0.8 * len(indices)))
    train_ds, val_ds = Subset(full_train, indices[:split]), Subset(full_eval, indices[split:] or indices[:1])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    num_classes = len(full_train.category_ids)
    if num_classes < 2:
        print("Warning: only one category exists; classification accuracy is not informative.")
    model = CustomCNN(num_classes).to(device)
    criterion = FocalCrossEntropy(gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    out_dir, log_dir = Path("outputs"), Path("logs")
    out_dir.mkdir(exist_ok=True); log_dir.mkdir(exist_ok=True)
    writer = SummaryWriter(log_dir=str(out_dir / "tensorboard"))
    history, best_loss, stale_epochs = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device, False)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        record = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                  "val_loss": val_loss, "val_accuracy": val_acc, "learning_rate": lr}
        history.append(record)
        for key, value in record.items():
            if key != "epoch": writer.add_scalar(key, value, epoch)
        sample_images, _ = next(iter(val_loader))
        writer.add_images("validation/object_crops", sample_images[:8], epoch)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:.3f} | val loss {val_loss:.4f} acc {val_acc:.3f} | lr {lr:.2e}")
        if val_loss < best_loss:
            best_loss, stale_epochs = val_loss, 0
            torch.save({"model_state_dict": model.state_dict(), "num_classes": num_classes,
                        "category_ids": full_train.category_ids, "image_size": args.image_size}, out_dir / "best_model.pt")
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print("Early stopping: validation loss did not improve.")
                break
    writer.close()
    (log_dir / "training_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best validation loss: {best_loss:.4f}. Metrics saved to {log_dir / 'training_metrics.json'}")


if __name__ == "__main__":
    main()
