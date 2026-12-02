"""Train the NEU-CLS six-class ResNet18 from Project 5 on a CPU.

This is a stand-alone training entry point, not an execution of every
cell in the teacher's notebook. It reuses the teacher's dataset split,
transform, optimizer, epoch limit, and early-stopping settings. A
pretrained RGB first convolution is projected to grayscale rather than
replaced with a frozen, randomly initialized convolution.

Run inside the Project 5 folder:
    & "C:\\Users\\jack\\Desktop\\niit\\深度学习\\.venv\\Scripts\\python.exe" .\\train_steel_resnet18.py
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, models, transforms


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NEU-CLS ResNet18 CPU training")
    parser.add_argument("--data-dir", type=Path, help="NEU-CLS image directory")
    parser.add_argument("--weights", type=Path, help="ResNet18 ImageNet state dict")
    parser.add_argument("--out-dir", type=Path, help="Output directory")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 2))
    return parser


@torch.inference_mode()
def extract_features(model: nn.Module, loader: DataLoader, description: str):
    model.eval()
    chunks = []
    targets = []
    total = len(loader)
    for batch_num, (images, labels) in enumerate(loader, 1):
        features = model(images)  # model.fc is Identity here
        chunks.append(features.cpu())
        targets.append(labels.cpu())
        if batch_num == 1 or batch_num % 10 == 0 or batch_num == total:
            print(f"  {description}: {batch_num}/{total} batches", flush=True)
    return torch.cat(chunks), torch.cat(targets)


def calculate_accuracy(linear: nn.Module, x: torch.Tensor, y: torch.Tensor):
    linear.eval()
    with torch.inference_mode():
        logits = linear(x)
        loss = nn.functional.cross_entropy(logits, y).item()
        prediction = logits.argmax(dim=1)
        accuracy = (prediction == y).float().mean().item() * 100
    return loss, accuracy


def main():
    args = make_parser().parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.threads < 1:
        raise SystemExit("ERROR: epochs, patience, batch-size, threads must be >= 1")

    root = Path(__file__).resolve().parent
    data_dir = args.data_dir or root / "NEU-CLS"
    weights_file = args.weights or root / "pretrained_model" / "resnet18-f37072fd.pth"
    out_dir = args.out_dir or root / "trained_models"
    if not data_dir.is_dir():
        raise SystemExit(f"ERROR: data directory not found: {data_dir}")
    if not weights_file.is_file():
        raise SystemExit(f"ERROR: pretrained ResNet18 weights missing: {weights_file}")

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    np.random.seed(42)

    image_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    dataset = datasets.ImageFolder(str(data_dir), transform=image_transform)
    classes = list(dataset.classes)
    if len(classes) != 6 or set(classes) != {"Cr", "In", "Pa", "PS", "RS", "Sc"}:
        raise SystemExit(f"ERROR: unexpected NEU-CLS class folders: {classes}")
    if len(dataset) != 1800:
        print(f"WARNING: found {len(dataset)} images, expected 1800", flush=True)

    indices = np.arange(len(dataset))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        stratify=dataset.targets,
        random_state=42,
    )
    print(f"Classes: {classes}", flush=True)
    print(f"Images: {len(dataset)} | train: {len(train_idx)} | validation: {len(val_idx)}", flush=True)
    print(f"Device: CPU | threads: {args.threads}", flush=True)
    print(f"Pretrained weights: {weights_file}", flush=True)

    # These ImageNet weights correspond to the ResNet18 used in the teacher's notebook.
    model = models.resnet18(weights=None)
    model.load_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))

    # A newly constructed frozen conv1 would discard useful ImageNet features.
    # Summing RGB kernels preserves their response when given one repeated gray value.
    original_conv = model.conv1
    gray_conv = nn.Conv2d(
        1, 64, kernel_size=7, stride=2, padding=3, bias=False
    )
    with torch.no_grad():
        gray_conv.weight.copy_(original_conv.weight.sum(dim=1, keepdim=True))
    model.conv1 = gray_conv
    feature_dim = model.fc.in_features
    model.fc = nn.Identity()
    model.eval()

    train_loader = DataLoader(Subset(dataset, train_idx.tolist()), batch_size=args.batch_size,
                              shuffle=False, num_workers=0)
    val_loader = DataLoader(Subset(dataset, val_idx.tolist()), batch_size=args.batch_size,
                            shuffle=False, num_workers=0)

    print("\n[1/3] Extracting frozen ResNet18 features (one-time CPU work)...", flush=True)
    train_x, train_y = extract_features(model, train_loader, "Train")
    val_x, val_y = extract_features(model, val_loader, "Validation")

    model.fc = nn.Linear(feature_dim, len(classes))
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)
    feature_batches = DataLoader(TensorDataset(train_x, train_y),
                                 batch_size=args.batch_size, shuffle=True, num_workers=0)

    print("\n[2/3] Training 6-class classification head...", flush=True)
    best_accuracy = -1.0
    best_epoch = -1
    best_fc = None
    stagnant = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.fc.train()
        for batch_x, batch_y in feature_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model.fc(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        train_loss, train_accuracy = calculate_accuracy(model.fc, train_x, train_y)
        val_loss, val_accuracy = calculate_accuracy(model.fc, val_x, val_y)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "train_acc_pct": train_accuracy,
                        "val_loss": val_loss, "val_acc_pct": val_accuracy})
        print(f"Epoch {epoch:02d}/{args.epochs} | "
              f"train_acc={train_accuracy:5.2f}% | val_acc={val_accuracy:5.2f}% | "
              f"val_loss={val_loss:.4f}", flush=True)

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch
            best_fc = copy.deepcopy(model.fc.state_dict())
            stagnant = 0
        else:
            stagnant += 1
        if stagnant >= args.patience:
            print(f"Early stopping after {args.patience} epochs without improvement.", flush=True)
            break

    assert best_fc is not None
    model.fc.load_state_dict(best_fc)
    model.eval()

    print("\n[3/3] Evaluating and exporting...", flush=True)
    with torch.inference_mode():
        preds = model.fc(val_x).argmax(dim=1).numpy()
    y_true = val_y.numpy()
    print(f"Best epoch: {best_epoch} | validation accuracy: {best_accuracy:.2f}%", flush=True)
    print("Confusion matrix (rows=true, columns=predicted; class order below):")
    print(classes)
    print(confusion_matrix(y_true, preds, labels=list(range(len(classes)))))
    print(classification_report(y_true, preds, target_names=classes, zero_division=0))

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "steel_resnet18_best.pth"
    meta_path = out_dir / "steel_resnet18_config.json"
    torch.save({
        "architecture": "resnet18",
        "model_state_dict": model.state_dict(),
        "class_names": classes,
        "image_size": [224, 224],
        "input_channels": 1,
        "mean": [0.5],
        "std": [0.5],
        "best_epoch": best_epoch,
        "validation_accuracy": accuracy_score(y_true, preds),
    }, model_path)
    meta_path.write_text(json.dumps({
        "architecture": "resnet18", "model_file": model_path.name,
        "class_names": classes, "class_to_idx": dataset.class_to_idx,
        "preprocessing": {"mode": "grayscale", "resize": [224, 224],
                          "mean": [0.5], "std": [0.5]},
        "split": "stratified 80/20, random_state=42 (matches class notebook)",
        "training": "ImageNet backbone frozen; CPU features cached; FC trained with Adam",
        "best_epoch": best_epoch, "validation_accuracy": accuracy_score(y_true, preds),
        "history": history,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSUCCESS - Saved model: {model_path}", flush=True)
    print(f"SUCCESS - Saved configuration: {meta_path}", flush=True)
    print("Note: validation accuracy is not an independent held-out test accuracy.", flush=True)


if __name__ == "__main__":
    main()