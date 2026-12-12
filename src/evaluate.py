"""Đánh giá trên tập test: từng exit head và cơ chế thoát sớm thật (qua gate).

    python -m src.evaluate --run-dir outputs/default
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score

from .config import Config
from .data import build_loader, load_splits
from .model import MultiExitConvNeXt


@torch.no_grad()
def predict_all_exits(model, loader, device):
    """Chạy cả 3 exit head trên toàn bộ tập (không qua gate). Trả về (labels [N], preds [3, N])."""
    labels, preds = [], []
    for images, y in loader:
        logits = model(images.to(device))["logits"]
        preds.append(torch.stack([out.argmax(1) for out in logits]).cpu())
        labels.append(y)
    return torch.cat(labels).numpy(), torch.cat(preds, dim=1).numpy()


def predict_dynamic(model, loader, threshold, device):
    """Suy luận thoát sớm: mỗi ảnh dừng ở exit đầu tiên có h_k >= threshold. Trả về (preds, exits)."""
    preds, exits = [], []
    for images, _ in loader:
        logits, exit_taken = model.forward_inference(images.to(device), threshold=threshold)
        preds.append(logits.argmax(1).cpu())
        exits.append(exit_taken.cpu())
    return torch.cat(preds).numpy(), torch.cat(exits).numpy()


def compute_metrics(name, labels, preds, exits, cfg, focus_idx):
    """Một dòng kết quả. exits: exit (1/2/3) mà từng ảnh đã dùng."""
    recall = recall_score(labels, preds, labels=[focus_idx], average=None, zero_division=0)[0]
    return {
        "config": name,
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "focus_recall": recall,
        "pct_exit1": (exits == 1).mean() * 100,
        "pct_exit2": (exits == 2).mean() * 100,
        "pct_exit3": (exits == 3).mean() * 100,
        "avg_cost": np.array(cfg.exit_costs)[exits - 1].mean(),
    }


def evaluate_seed(cfg, run_dir, seed, test_df, loader, class_names, device):
    print(f"\n{'#' * 70}\nTẬP TEST - SEED {seed}\n{'#' * 70}")
    model = MultiExitConvNeXt(len(class_names), cfg.dropout, pretrained=False).to(device)
    model.load_state_dict(torch.load(run_dir / f"best_model_seed_{seed}.pt", map_location=device))
    model.eval()

    focus_idx = class_names.index(cfg.focus_class)
    labels, exit_preds = predict_all_exits(model, loader, device)

    rows = []
    for k, preds in enumerate(exit_preds, start=1):
        print(f"\n[Exit {k}]")
        print(classification_report(labels, preds, labels=range(len(class_names)),
                                    target_names=class_names, digits=4, zero_division=0))
        exits = np.full(len(labels), k)
        rows.append(compute_metrics(f"Luôn Exit {k}", labels, preds, exits, cfg, focus_idx))

    for threshold in cfg.gate_thresholds:
        preds, exits = predict_dynamic(model, loader, threshold, device)
        rows.append(compute_metrics(f"Dynamic th={threshold}", labels, preds, exits, cfg, focus_idx))

    table = pd.DataFrame(rows)
    table.to_csv(run_dir / f"test_metrics_seed_{seed}.csv", index=False)
    print(f"Tổng hợp (focus_recall = recall lớp '{cfg.focus_class}'; avg_cost là chi phí tương đối):")
    print(table.to_string(index=False, float_format="%.4f"))

    # Ảnh thuộc lớp khó bị Exit 3 đoán sai (loader test không shuffle nên khớp thứ tự test_df)
    final_preds = exit_preds[-1]
    wrong = np.flatnonzero((labels == focus_idx) & (final_preds != focus_idx))
    errors = pd.DataFrame({
        "file": [Path(test_df["filepath"].iloc[i]).name for i in wrong],
        "predicted": [class_names[final_preds[i]] for i in wrong],
    })
    errors.to_csv(run_dir / f"focus_errors_seed_{seed}.csv", index=False)
    print(f"\nẢnh '{cfg.focus_class}' bị Exit 3 đoán sai: {len(errors)}/{(labels == focus_idx).sum()}")
    if len(errors):
        print(errors.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Đánh giá model đã huấn luyện trên tập test")
    parser.add_argument("--run-dir", default="outputs/default", help="output_dir của lần huấn luyện")
    parser.add_argument("--data-dir", help="ghi đè data_dir đã lưu khi huấn luyện")
    parser.add_argument("--seeds", type=int, nargs="+", help="mặc định: mọi seed đã huấn luyện xong")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    cfg = Config.load(run_dir / "config.yaml", data_dir=args.data_dir)
    summary = pd.read_csv(run_dir / "seeds_summary.csv")
    print(summary.to_string(index=False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits, class_names = load_splits(cfg.data_dir)
    loader = build_loader(splits["test"], cfg)
    for seed in args.seeds or summary["seed"].tolist():
        evaluate_seed(cfg, run_dir, seed, splits["test"], loader, class_names, device)


if __name__ == "__main__":
    main()
