"""Huấn luyện MultiExitConvNeXt trên một hoặc nhiều seed.

    python train.py --data_dir /duong/dan/dataset
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

from .config import Config
from .data import build_loader, load_splits, print_split_summary
from .losses import FocalLoss, MultiExit_SelfKDLoss
from .model import MultiExitConvNeXt
from .plots import plot_history

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_criterion(cfg, train_labels, num_classes):
    """Focal Loss có trọng số lớp (tính từ tập train) bọc trong loss multi-exit."""
    weights = compute_class_weight("balanced", classes=np.arange(num_classes), y=train_labels)
    alpha = torch.tensor(weights ** cfg.class_weight_power, dtype=torch.float32)
    return MultiExit_SelfKDLoss(
        base_criterion=FocalLoss(alpha=alpha, gamma=cfg.focal_gamma),
        T=cfg.kd_temperature,
        max_lambda_kd=cfg.max_lambda_kd,
        lambda_feat=cfg.lambda_feat,
        max_beta_cost=cfg.max_beta_cost,
        exit_weights=cfg.exit_weights,
        exit_costs=cfg.exit_costs,
    )


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Trả về (loss, accuracy của Exit 3)."""
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss, _ = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * labels.size(0)
        correct += (outputs["logits"][2].argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Trả về (loss, accuracy của Exit 3, [Macro-F1 của từng exit])."""
    model.eval()
    loss_sum, all_labels, all_preds = 0.0, [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss, _ = criterion(outputs, labels)

        loss_sum += loss.item() * labels.size(0)
        all_labels.append(labels.cpu())
        all_preds.append(torch.stack([y.argmax(1) for y in outputs["logits"]]).cpu())

    labels = torch.cat(all_labels).numpy()
    preds = torch.cat(all_preds, dim=1).numpy()  # [3, N]
    f1s = [float(f1_score(labels, p, average="macro")) for p in preds]
    return loss_sum / len(labels), float(accuracy_score(labels, preds[2])), f1s


def train_seed(cfg, seed, splits, num_classes, device):
    """Huấn luyện một seed, lưu best model + history, trả về một dòng tổng kết."""
    print(f"\n========== SEED {seed} ==========")
    seed_everything(seed)

    train_loader = build_loader(splits["train"], cfg, is_training=True, seed=seed)
    val_loader = build_loader(splits["valid"], cfg)

    model = MultiExitConvNeXt(num_classes=num_classes, dropout_p=cfg.dropout).to(device)
    criterion = build_criterion(cfg, splits["train"]["label_idx"].values, num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr * cfg.min_lr_ratio
    )

    output_dir = Path(cfg.output_dir)
    model_path = output_dir / f"best_model_seed_{seed}.pt"
    history_path = output_dir / f"history_seed_{seed}.json"
    best_f1, best_epoch = -1.0, 0
    epochs_log = []

    print(f"{'Epoch':<7} | {'Tr Loss':<8} | {'Tr Acc':<7} | {'Val Loss':<8} | {'Val Acc':<7} | "
          f"{'F1 (E1 / E2 / E3)':<21} | {'W-F1':<7} | Status")
    print("-" * 100)

    for epoch in range(1, cfg.epochs + 1):
        # Làm ấm lambda_kd và beta_cost (epoch tính từ 0), giữ nguyên sau khi đạt đỉnh
        criterion.update_schedules(
            min(epoch - 1, cfg.kd_peak_epoch), cfg.kd_peak_epoch, warmup_epochs=cfg.kd_warmup_epochs
        )
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, f1s = validate(model, val_loader, criterion, device)
        scheduler.step()

        weighted_f1 = sum(w * f for w, f in zip(cfg.val_f1_weights, f1s))
        if epoch <= cfg.save_after_epoch:
            status = f"[Warmup <= {cfg.save_after_epoch}]"
        elif weighted_f1 > best_f1:
            best_f1, best_epoch = weighted_f1, epoch
            torch.save(model.state_dict(), model_path)
            status = "[Saved Best]"
        else:
            status = ""

        epochs_log.append({
            "epoch": epoch,
            "train_loss": train_loss, "val_loss": val_loss,
            "train_acc": train_acc, "val_acc": val_acc,
            "val_f1": weighted_f1,
            "val_f1_e1": f1s[0], "val_f1_e2": f1s[1], "val_f1_e3": f1s[2],
        })
        # Ghi sau mỗi epoch để không mất lịch sử nếu tiến trình bị ngắt
        history_path.write_text(
            json.dumps({"seed": seed, "best_epoch": best_epoch, "epochs": epochs_log}, indent=2)
        )

        f1_str = " / ".join(f"{f:.3f}" for f in f1s)
        print(f"{epoch:02d}/{cfg.epochs:02d}   | {train_loss:<8.4f} | {train_acc*100:<6.2f}% | "
              f"{val_loss:<8.4f} | {val_acc*100:<6.2f}% | {f1_str:<21} | {weighted_f1:<7.4f} | {status}",
              flush=True)

    plot_history(history_path, output_dir / f"curves_seed_{seed}.png")
    print(f"Đã lưu best model seed {seed} (epoch {best_epoch}, W-F1 {best_f1:.4f}): {model_path}")
    return {"seed": seed, "best_epoch": best_epoch, "best_val_f1": best_f1}


def update_summary(output_dir, row):
    """Thêm/cập nhật một seed trong seeds_summary.csv, giữ lại các seed đã chạy trước đó."""
    path = Path(output_dir) / "seeds_summary.csv"
    df = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old[old["seed"] != row["seed"]], df])
    df.sort_values("best_val_f1", ascending=False).to_csv(path, index=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện MultiExitConvNeXt")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    # Các tham số dưới đây ghi đè giá trị trong file config
    parser.add_argument("--data_dir", help="thư mục chứa train/ valid/ test/")
    parser.add_argument("--output_dir", help="nơi lưu checkpoint, log và kết quả")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--save_after_epoch", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--num_workers", type=int)
    # Dùng cho thí nghiệm đối chứng
    parser.add_argument("--max_lambda_kd", type=float, help="0 = tắt cả logit KD và feature KD")
    parser.add_argument("--exit_weights", type=float, nargs=3, help="0 0 1 = chỉ huấn luyện Exit 3")
    parser.add_argument("--val_f1_weights", type=float, nargs=3)
    return parser.parse_args()


def main():
    overrides = vars(parse_args())
    cfg = Config.load(overrides.pop("config"), **overrides)
    if cfg.save_after_epoch >= cfg.epochs:
        raise SystemExit(
            f"save_after_epoch ({cfg.save_after_epoch}) phải nhỏ hơn epochs ({cfg.epochs}), "
            "nếu không sẽ không có model nào được lưu."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị: {device} | Output: {cfg.output_dir}")

    splits, class_names = load_splits(cfg.data_dir)
    print_split_summary(splits)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(output_dir / "config.yaml")

    for seed in cfg.seeds:
        update_summary(output_dir, train_seed(cfg, seed, splits, len(class_names), device))


if __name__ == "__main__":
    main()
