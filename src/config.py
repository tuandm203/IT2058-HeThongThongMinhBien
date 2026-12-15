"""Cấu hình huấn luyện: đọc từ YAML, ghi đè bằng tham số dòng lệnh."""
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


@dataclass
class Config:
    """Ý nghĩa từng tham số xem trong configs/default.yaml."""
    data_dir: str
    image_size: list
    num_workers: int
    output_dir: str
    seeds: list
    epochs: int
    batch_size: int
    lr: float
    min_lr_ratio: float
    weight_decay: float
    save_after_epoch: int
    dropout: float
    focal_gamma: float
    class_weight_power: float
    kd_temperature: float
    max_lambda_kd: float
    lambda_feat: float
    max_beta_cost: float
    exit_weights: list
    exit_costs: list
    kd_warmup_epochs: int
    kd_peak_epoch: int
    val_f1_weights: list
    gate_thresholds: list
    focus_class: str
    # Có mặc định để config.yaml của các lần chạy cũ vẫn đọc được và giữ đúng cách xử lý cũ
    zoom_roi: bool = False

    @classmethod
    def load(cls, path, **overrides):
        """Đọc YAML rồi áp dụng các giá trị ghi đè khác None."""
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        values.update({k: v for k, v in overrides.items() if v is not None})

        names = {f.name for f in fields(cls)}
        required = {f.name for f in fields(cls) if f.default is MISSING}
        missing, unknown = required - values.keys(), values.keys() - names
        if missing or unknown:
            raise ValueError(
                f"Config {path} không hợp lệ. Thiếu: {sorted(missing)}, "
                f"không nhận diện được: {sorted(unknown)}"
            )
        return cls(**values)

    def save(self, path):
        Path(path).write_text(
            yaml.safe_dump(asdict(self), sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
