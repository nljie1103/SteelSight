"""Train the two missing models from Project 5: classroom CNN and VGG19.

The saved .pth files are full model checkpoints compatible with web/steel_core.py.
Train/validation split and preprocessing match the original classroom notebook
and the existing train_steel_resnet18.py script (80/20 stratified, seed 42).
This script does NOT modify the successful ResNet18 checkpoint.

Examples (PowerShell from Project 5 folder):
  & "C:\\Dev\\python\\python314\\python.exe" .\\train_additional_models.py --model cnn
  & "C:\\Dev\\python\\python314\\python.exe" .\\train_additional_models.py --model vgg19
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "web"))
from model_defs import build_model  # noqa: E402


@torch.inference_mode()
def get_frozen_vgg_features(model, loader, name):
    """Cache fixed conv features one time to avoid rerunning VGG19 each epoch."""
    model.features.eval()
    result_x, result_y = [], []
    for i, (images, labels) in enumerate(loader, 1):
        features = torch.flatten(model.avgpool(model.features(images)), 1)
        result_x.append(features.cpu())
        result_y.append(labels.cpu())
        if i == 1 or i % 5 == 0 or i == len(loader):
            print(f"  {name}: {i}/{len(loader)} batches", flush=True)
    return torch.cat(result_x), torch.cat(result_y)


def evaluate_batches(model, loader, vgg_cached=False):
    model.eval()
    losses, predictions, actual = [], [], []
    with torch.inference_mode():
        for images, labels in loader:
            outputs = model.classifier(images) if vgg_cached else model(images)
            losses.append((nn.functional.cross_entropy(outputs, labels, reduction="sum")).item())
            predictions.append(outputs.argmax(1).cpu().numpy())
            actual.append(labels.numpy())
    y = np.concatenate(actual)
    preds = np.concatenate(predictions)
    return float(sum(losses) / len(y)), float(accuracy_score(y, preds)*100), y, preds


def train_one(which, args, dataset, train_indices, val_indices):
    classes = dataset.classes
    if which == "vgg19":
        pretrained_file = ROOT / "pretrained_model" / "vgg19-dcbb9e9d.pth"
        if not pretrained_file.is_file():
            raise FileNotFoundError(f"Missing VGG19 pretrained file: {pretrained_file}")
        print("Loading VGG19 ImageNet weights; this file is roughly 550 MB on disk.", flush=True)
        pretrained = torch.load(pretrained_file, map_location="cpu", weights_only=True)
        network = build_model("vgg19", len(classes), pretrained_state=pretrained)
        del pretrained
        for param in network.features.parameters():
            param.requires_grad_(False)
        network.features.eval()
    else:
        network = build_model("cnn", len(classes))
    train_raw = DataLoader(Subset(dataset, train_indices.tolist()), batch_size=args.batch_size,
                           shuffle=True, num_workers=0)
    val_raw = DataLoader(Subset(dataset, val_indices.tolist()), batch_size=args.batch_size,
                         shuffle=False, num_workers=0)
    if which == "vgg19":
        # Use non-shuffled extraction to permit reproducible validation matrices.
        train_extraction_loader = DataLoader(Subset(dataset, train_indices.tolist()), batch_size=args.batch_size,
                                             shuffle=False, num_workers=0)
        print("Extracting VGG19 frozen conv features once (slow on CPU)...", flush=True)
        train_x, train_y = get_frozen_vgg_features(network, train_extraction_loader, "Train")
        val_x, val_y = get_frozen_vgg_features(network, val_raw, "Validation")
        train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=args.batch_size, shuffle=False)
        optimizer = torch.optim.Adam(network.classifier.parameters(), lr=args.learning_rate)
        trainable = lambda x: network.classifier(x)
    else:
        train_loader, val_loader = train_raw, val_raw
        optimizer = torch.optim.Adam(network.parameters(), lr=args.learning_rate)
        trainable = network

    count_trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
    count_total = sum(p.numel() for p in network.parameters())
    print(f"Model={which}, parameters={count_total:,}, trainable={count_trainable:,}", flush=True)
    best_state = None
    best_acc = -1.0
    best_epoch = 0
    idle = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        if which == "vgg19":
            network.classifier.train()
        else:
            network.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = trainable(batch_x)
            loss = nn.functional.cross_entropy(logits, batch_y)
            loss.backward()
            optimizer.step()
        t_loss, t_acc, _, _ = evaluate_batches(network, train_loader, vgg_cached=which == "vgg19")
        v_loss, v_acc, _, _ = evaluate_batches(network, val_loader, vgg_cached=which == "vgg19")
        history.append({"epoch": epoch, "train_loss": t_loss, "val_loss": v_loss,
                        "train_acc_pct": t_acc, "val_acc_pct": v_acc})
        print(f"{which:6s} Epoch {epoch:02d}/{args.epochs} | train={t_acc:.2f}% | "
              f"val={v_acc:.2f}% | val_loss={v_loss:.4f}", flush=True)
        if v_acc > best_acc:
            best_acc, best_epoch, idle = v_acc, epoch, 0
            best_state = copy.deepcopy(network.classifier.state_dict() if which == "vgg19" else network.state_dict())
        else:
            idle += 1
            if idle >= args.patience:
                print(f"Early stopping (patience={args.patience}).", flush=True)
                break
    if best_state is None:
        raise RuntimeError("No model checkpoint was selected")
    if which == "vgg19":
        network.classifier.load_state_dict(best_state)
    else:
        network.load_state_dict(best_state)
    _, best_final_acc, truth, guess = evaluate_batches(network, val_loader, vgg_cached=which == "vgg19")
    cm = confusion_matrix(truth, guess, labels=list(range(len(classes))))
    metrics = {
        "accuracy": float(accuracy_score(truth, guess)),
        "precision_macro": float(precision_score(truth, guess, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(truth, guess, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(truth, guess, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }
    print(f"Best epoch: {best_epoch} | validation accuracy: {best_final_acc:.2f}%", flush=True)
    print("Classes:",classes, "\nConfusion matrix:\n", cm, flush=True)
    print(classification_report(truth, guess, target_names=classes, zero_division=0), flush=True)

    out = ROOT / "trained_models"
    out.mkdir(exist_ok=True)
    ckpt_path = out / f"steel_{which}_best.pth"
    config_path = out / f"steel_{which}_config.json"
    torch.save({"architecture": which, "model_state_dict": network.state_dict(),
                "class_names": classes, "input_channels": 1,
                "image_size": [224,224], "mean": [0.5], "std": [0.5],
                "best_epoch": best_epoch, "validation_accuracy": metrics["accuracy"]}, ckpt_path)
    config_path.write_text(json.dumps({
        "architecture":which,"model_file":ckpt_path.name,"class_names":classes,
        "class_to_idx":dataset.class_to_idx,
        "preprocessing":{"mode":"grayscale","resize":[224,224],"mean":[0.5],"std":[0.5]},
        "split":"stratified 80/20, random_state=42",
        "training": ("Classroom CNN from scratch, Adam; 3 Conv/Pool + 2 dense layers" if which == "cnn" else
                     "Teacher VGG19 classifier architecture; frozen ImageNet conv features cached; RGB conv converted to grayscale by summing weights"),
        "epochs_requested":args.epochs,"early_stopping_patience":args.patience,
        "optimizer":"Adam", "learning_rate":args.learning_rate,
        "total_parameters":count_total,"trainable_parameters":count_trainable,
        "best_epoch":best_epoch,"validation_accuracy":metrics["accuracy"],
        "metrics":metrics,"history":history,
    },ensure_ascii=False,indent=2), encoding="utf-8")
    print(f"SUCCESS - Saved model: {ckpt_path}\nSUCCESS - Saved config: {config_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Train classroom NEU-CLS CNN and/or VGG19 models on CPU")
    p.add_argument("--model",choices=("cnn","vgg19","all"),required=True)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--patience",type=int,default=10)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--threads",type=int,default=min(4, os.cpu_count() or 2))
    p.add_argument("--learning-rate",type=float,default=0.001)
    args = p.parse_args()
    if min(args.epochs,args.patience,args.batch_size,args.threads) < 1 or args.learning_rate <= 0:
        p.error("Epochs, patience, batch size, threads must be >0; learning rate must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    np.random.seed(42)
    data_dir = ROOT / "NEU-CLS"
    if not data_dir.is_dir():
        raise SystemExit(f"NEU-CLS folder not found: {data_dir}")
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    dataset = datasets.ImageFolder(str(data_dir),transform=transform)
    if set(dataset.classes) != {"Cr","In","Pa","PS","RS","Sc"}:
        raise SystemExit(f"Unexpected dataset categories: {dataset.classes}")
    train_idx, val_idx = train_test_split(np.arange(len(dataset)),test_size=0.2,
                                          stratify=dataset.targets,random_state=42)
    print(f"Dataset: {len(dataset)} images | train={len(train_idx)} | validation={len(val_idx)}")
    print("Classes:", dataset.classes)
    for which in (("cnn","vgg19") if args.model == "all" else (args.model,)):
        train_one(which,args,dataset,train_idx,val_idx)
    print("All requested models have finished. Validation data were used for checkpoint selection; not an independent test.")


if __name__ == "__main__":
    main()
