import argparse
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

from prepare_data import crop_hand_square_rgb

OUT_DIR = Path("outputs")
IMG_SIZE = 128
SEED = 42


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


class HaGRIDCropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.filepaths = df["filepath"].tolist()
        self.bboxes = df[["x", "y", "w", "h"]].values.tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        img = Image.open(self.filepaths[idx]).convert("RGB")
        crop = crop_hand_square_rgb(img, self.bboxes[idx], expand=1.35)
        if self.transform:
            crop = self.transform(crop)
        return crop, self.labels[idx]


def get_transforms(augment: bool):
    aug_ops = (
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(20, fill=0),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.88, 1.12), fill=0),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
        ]
        if augment
        else []
    )
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            *aug_ops,
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(arch: str, num_classes: int):
    if arch == "custom_cnn":
        return CustomCNN(num_classes)
    if arch == "shufflenetv2":
        model = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
        return model
    if arch == "mobilenetv3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        in_f = model.classifier[3].in_features
        model.classifier[2] = nn.Dropout(p=0.3, inplace=True)
        model.classifier[3] = nn.Linear(in_f, num_classes)
        return model
    raise ValueError(f"Arsitektur tidak dikenal: {arch}")


def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    preds_all, targets_all = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            preds_all.extend(logits.argmax(dim=1).cpu().numpy())
            targets_all.extend(y.cpu().numpy())

    return {
        "loss": total_loss / len(loader.dataset),
        "acc": accuracy_score(targets_all, preds_all),
        "precision": precision_score(targets_all, preds_all, average="macro", zero_division=0),
        "recall": recall_score(targets_all, preds_all, average="macro", zero_division=0),
        "f1": f1_score(targets_all, preds_all, average="macro", zero_division=0),
        "preds": np.array(preds_all),
        "targets": np.array(targets_all),
    }


def benchmark_pytorch_cpu(model, runs: int = 80):
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        elapsed = time.perf_counter() - t0
    ms = (elapsed / runs) * 1000.0
    return ms, 1000.0 / ms


def export_and_benchmark_onnx(model, onnx_path: Path, runs: int = 100):
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    try:
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
        )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    x_np = dummy.numpy()
    for _ in range(10):
        _ = sess.run(None, {inp_name: x_np})
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = sess.run(None, {inp_name: x_np})
    elapsed = time.perf_counter() - t0
    ms = (elapsed / runs) * 1000.0
    return ms, 1000.0 / ms


def run_experiment(cfg, train_df, val_df, test_df, class_names, args, device):
    name = cfg["name"]
    arch = cfg["arch"]
    augment = cfg["augment"]
    label_smooth = cfg["label_smoothing"]

    print(f"\n{'='*65}")
    print(f"EKSPERIMEN: {name} | Arch: {arch} | Augmentasi: {augment}")
    print(f"{'='*65}")

    train_ds = HaGRIDCropDataset(train_df, transform=get_transforms(augment=augment))
    val_ds = HaGRIDCropDataset(val_df, transform=get_transforms(augment=False))
    test_ds = HaGRIDCropDataset(test_df, transform=get_transforms(augment=False))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(arch, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smooth)

    total_epochs = 2 if args.quick_test else cfg["epochs"]
    lr = 1e-3 if arch == "custom_cnn" else 4e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_val_f1 = -1.0
    best_ckpt_path = OUT_DIR / f"model_{name}.pth"
    t_start = time.perf_counter()

    for epoch in range(1, total_epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{total_epochs:02d}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)
        val_res = evaluate_model(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_res["loss"])
        history["val_acc"].append(val_res["acc"])
        history["val_f1"].append(val_res["f1"])

        marker = ""
        if val_res["f1"] > best_val_f1:
            best_val_f1 = val_res["f1"]
            torch.save(
                {
                    "experiment": name,
                    "arch": arch,
                    "img_size": IMG_SIZE,
                    "class_names": class_names,
                    "state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )
            marker = " *BEST*"

        print(
            f"  Epoch {epoch:02d}/{total_epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_res['loss']:.4f} | "
            f"Val Acc: {val_res['acc']*100:.2f}% | Val F1: {val_res['f1']*100:.2f}%{marker}"
        )

    train_minutes = (time.perf_counter() - t_start) / 60.0

    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_res = evaluate_model(model, test_loader, criterion, device)

    ms_cpu, fps_cpu = benchmark_pytorch_cpu(model)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    size_mb = best_ckpt_path.stat().st_size / (1024 * 1024)

    print(
        f"  [HASIL TEST UNSEEN USERS] Acc: {test_res['acc']*100:.2f}% | "
        f"Prec: {test_res['precision']*100:.2f}% | Rec: {test_res['recall']*100:.2f}% | "
        f"Macro F1: {test_res['f1']*100:.2f}% | CPU: {ms_cpu:.1f} ms ({fps_cpu:.1f} FPS)"
    )

    with open(OUT_DIR / f"history_{name}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    summary = {
        "experiment": name,
        "architecture": arch,
        "augment": augment,
        "label_smoothing": label_smooth,
        "best_val_f1": round(best_val_f1 * 100, 2),
        "test_accuracy": round(test_res["acc"] * 100, 2),
        "test_precision": round(test_res["precision"] * 100, 2),
        "test_recall": round(test_res["recall"] * 100, 2),
        "test_macro_f1": round(test_res["f1"] * 100, 2),
        "params_M": round(params_m, 2),
        "size_MB": round(size_mb, 2),
        "cpu_latency_ms": round(ms_cpu, 2),
        "cpu_fps": round(fps_cpu, 1),
        "train_minutes": round(train_minutes, 2),
    }
    return summary, history, test_res, model


def save_plots(results_df, histories, best_name, best_test_res, class_names):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for exp_name, hist in histories.items():
        epochs = range(1, len(hist["val_acc"]) + 1)
        axes[0].plot(epochs, [v * 100 for v in hist["val_acc"]], marker="o", label=exp_name)
        axes[1].plot(epochs, hist["val_loss"], marker="o", label=exp_name)

    axes[0].set_title("Validation Accuracy per Epoch (Unseen Users)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation Loss per Epoch (Unseen Users)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "plot_training_curves.png", dpi=150)
    plt.close()

    fig, ax1 = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results_df))
    w = 0.35
    ax1.bar(x - w / 2, results_df["test_accuracy"], width=w, label="Test Accuracy (%)", color="#2563EB")
    ax1.bar(x + w / 2, results_df["test_macro_f1"], width=w, label="Test Macro F1 (%)", color="#10B981")
    ax1.set_xticks(x)
    ax1.set_xticklabels(results_df["experiment"], rotation=15, ha="right")
    ax1.set_ylabel("Skor (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Perbandingan 4 Eksperimen HaGRID 30k pada Test Set")
    ax1.legend(loc="lower left")
    ax1.grid(axis="y", alpha=0.3)

    for idx, row in results_df.iterrows():
        ax1.text(idx - w / 2, row["test_accuracy"] + 1.2, f"{row['test_accuracy']:.1f}%", ha="center", fontsize=8)
        ax1.text(idx + w / 2, row["test_macro_f1"] + 1.2, f"{row['test_macro_f1']:.1f}%", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "plot_model_comparison.png", dpi=150)
    plt.close()

    cm = confusion_matrix(best_test_res["targets"], best_test_res["preds"])
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix Test Set - {best_name}")
    plt.xlabel("Prediksi Model")
    plt.ylabel("Label Sebenarnya")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix_best.png", dpi=150)
    plt.close()

    report_txt = classification_report(
        best_test_res["targets"], best_test_res["preds"], target_names=class_names, digits=4, zero_division=0
    )
    with open(OUT_DIR / "classification_report_best.txt", "w", encoding="utf-8") as f:
        f.write(f"Model Terbaik: {best_name}\n\n")
        f.write(report_txt)


def main():
    parser = argparse.ArgumentParser(description="Training 4 Eksperimen CNN RGB pada HaGRID 30k (CPU)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=2, help="2 = ~7700 train img (cepat), 1 = penuh ~15400 img")
    parser.add_argument("--quick-test", action="store_true", help="Uji cepat 2 epoch subset kecil")
    parser.add_argument("--only", type=str, default="", help="Jalankan 1 eksperimen tertentu saja")
    args = parser.parse_args()

    set_seed()
    torch.set_num_threads(os.cpu_count() or 4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | CPU Threads: {torch.get_num_threads()} | Train Stride: {args.stride}")

    df = pd.read_csv(OUT_DIR / "dataset_splits.csv")
    with open(OUT_DIR / "class_mapping.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    class_names = meta["class_names"]

    train_df = df[df["split"] == "train"].iloc[:: args.stride].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if args.quick_test:
        train_df = train_df.groupby("label").head(30).reset_index(drop=True)
        val_df = val_df.groupby("label").head(15).reset_index(drop=True)
        test_df = test_df.groupby("label").head(15).reset_index(drop=True)
        print("[MODE QUICK-TEST] Subset kecil untuk cek alur kode & ekspor ONNX.")

    print(f"Jumlah sampel -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    experiments = [
        {"name": "exp1_custom_cnn",        "arch": "custom_cnn",        "augment": True,  "label_smoothing": 0.0, "epochs": 10},
        {"name": "exp2_shufflenetv2",      "arch": "shufflenetv2",      "augment": True,  "label_smoothing": 0.1, "epochs": 10},
        {"name": "exp3_mobilenetv3_noaug", "arch": "mobilenetv3_small", "augment": False, "label_smoothing": 0.0, "epochs": 10},
        {"name": "exp4_mobilenetv3_aug",   "arch": "mobilenetv3_small", "augment": True,  "label_smoothing": 0.1, "epochs": 10},
    ]

    if args.only:
        experiments = [e for e in experiments if e["name"] == args.only]
        if not experiments:
            raise ValueError(f"Nama eksperimen '{args.only}' tidak ditemukan.")

    summaries, histories = [], {}
    best_overall_f1 = -1.0
    best_bundle = None

    for cfg in experiments:
        summary, hist, test_res, model = run_experiment(
            cfg, train_df, val_df, test_df, class_names, args, device
        )
        summaries.append(summary)
        histories[cfg["name"]] = hist

        res_df = pd.DataFrame(summaries)
        res_df.to_csv(OUT_DIR / "experiment_results.csv", index=False)

        if summary["test_macro_f1"] > best_overall_f1:
            best_overall_f1 = summary["test_macro_f1"]
            best_bundle = (cfg, test_res, model)

    results_df = pd.DataFrame(summaries)
    best_cfg, best_test_res, best_model = best_bundle
    save_plots(results_df, histories, best_cfg["name"], best_test_res, class_names)

    onnx_path = OUT_DIR / "best_gesture_model.onnx"
    ms_onnx, fps_onnx = export_and_benchmark_onnx(best_model.cpu(), onnx_path)
    best_meta = {
        "best_experiment": best_cfg["name"],
        "architecture": best_cfg["arch"],
        "img_size": IMG_SIZE,
        "class_names": class_names,
        "test_accuracy": round(best_test_res["acc"] * 100, 2),
        "test_macro_f1": best_overall_f1,
        "onnx_latency_ms": round(ms_onnx, 2),
        "onnx_fps": round(fps_onnx, 1),
    }
    with open(OUT_DIR / "best_model_meta.json", "w", encoding="utf-8") as f:
        json.dump(best_meta, f, indent=2)

    print("\n" + "=" * 65)
    print("RINGKASAN AKHIR SELURUH EKSPERIMEN (HAGRID 30K)")
    print("=" * 65)
    print(results_df[["experiment", "test_accuracy", "test_macro_f1", "size_MB", "cpu_fps", "train_minutes"]].to_string(index=False))
    print(f"\n[OK] Model TERBAIK ({best_cfg['name']}) diekspor ke: {onnx_path}")
    print(f"[OK] Benchmark ONNX Runtime CPU: {ms_onnx:.2f} ms/frame ({fps_onnx:.1f} FPS)")


if __name__ == "__main__":
    main()