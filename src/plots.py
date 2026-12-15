"""Vẽ đồ thị hội tụ và ảnh so sánh trước/sau tiền xử lý (lưu ra file, không cần màn hình)."""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import DEFAULT_CONFIG, Config
from .data import load_splits
from .preprocess import preprocess_ultrasound_image


def plot_history(history_path, save_path):
    """Vẽ loss và accuracy/F1 theo epoch của một seed."""
    history = json.loads(Path(history_path).read_text())
    log, best_epoch = history["epochs"], history["best_epoch"]
    epochs = [e["epoch"] for e in log]

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(16, 6))
    ax_loss.plot(epochs, [e["train_loss"] for e in log], "b-o", label="Train Loss")
    ax_loss.plot(epochs, [e["val_loss"] for e in log], "r-s", label="Val Loss")
    ax_loss.set(title=f"Loss (seed {history['seed']})", ylabel="Loss")

    ax_acc.plot(epochs, [e["train_acc"] * 100 for e in log], "b-o", label="Train Acc (Exit 3)")
    ax_acc.plot(epochs, [e["val_acc"] * 100 for e in log], "r-s", label="Val Acc (Exit 3)")
    ax_acc.plot(epochs, [e["val_f1"] * 100 for e in log], ":^", color="purple",
                label="Val W-F1 (có trọng số theo exit)")
    ax_acc.set(title=f"Accuracy & F1 (seed {history['seed']})", ylabel="%")

    for ax in (ax_loss, ax_acc):
        if best_epoch:
            ax.axvline(best_epoch, color="green", linestyle="--", label=f"Best Epoch ({best_epoch})")
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_preprocessing(df, save_path, num_samples=4, seed=42, zoom_roi=False):
    """Lưu ảnh so sánh ảnh gốc và ảnh sau khi che UI + cắt ROI."""
    samples = df.sample(min(num_samples, len(df)), random_state=seed)
    fig, axes = plt.subplots(len(samples), 2, figsize=(12, 4 * len(samples)), squeeze=False)
    for (ax_raw, ax_roi), row in zip(axes, samples.itertuples()):
        raw = cv2.imread(row.filepath)
        ax_raw.imshow(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
        ax_raw.set_title(f"GỐC - {row.label}\n{Path(row.filepath).name}")
        processed = preprocess_ultrasound_image(row.filepath, zoom_roi=zoom_roi)
        ax_roi.imshow(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
        ax_roi.set_title("ĐÃ XỬ LÝ (Masked + ROI)")
        ax_raw.axis("off")
        ax_roi.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Xem thử ảnh sau tiền xử lý")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="lấy zoom_roi từ file này")
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/preprocess_samples.png")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    splits, _ = load_splits(args.data_dir)
    plot_preprocessing(splits["train"], args.output, args.num_samples, args.seed,
                       zoom_roi=Config.load(args.config).zoom_roi)
    print(f"Đã lưu: {args.output}")
