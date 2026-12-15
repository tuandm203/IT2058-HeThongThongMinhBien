# Phân loại mặt cắt siêu âm tim thai nhi 3 tháng đầu bằng Deep Learning

Đồ án tốt nghiệp — phân loại mặt cắt (view) siêu âm tim thai giai đoạn 3 tháng đầu
thai kỳ, dựa trên **ConvNeXt**, hướng tới triển khai trên thiết bị biên (Jetson Nano).

## Giới thiệu

Siêu âm tim thai giai đoạn 3 tháng đầu còn ít được nghiên cứu: tim thai rất nhỏ, độ
phân giải thấp, ảnh nhiều nhiễu và ảnh hưởng của chuyển động thai nhi. Đề tài xây dựng
mô hình tự động phân loại mặt cắt tim thai thành các nhãn chuẩn.

## Bài toán & dữ liệu

- **Bài toán:** phân loại ảnh nhiều lớp (5 nhãn), dữ liệu mất cân bằng.
- **Dataset:** FEFT (Fetal Echocardiography First Trimester Dataset) — Figshare,
  thu thập bởi GINECHO & ĐH Y Dược Craiova (Romania). Tập test: 1.379 ảnh.
- **5 nhãn:** `Aorta`, `Flows`, `V-sign`, `X-sign` (khó nhất, thiểu số), `Other`.

## Hướng tiếp cận

- **Baseline paper:** DenseNet-201 + CBAM + Focal Loss + Progressive 3-Phase KD → Macro F1 = 93.00%.
- **Hiện tại:** ConvNeXt-Tiny + Focal Loss → Macro F1 = 95.08% (+2.08% so với paper).
- **Mục tiêu Q1:** mạng **multi-exit (suy luận theo độ khó)** + **knowledge distillation
  tập trung lớp khó** + tối ưu triển khai trên **Jetson Nano**.
  Chi tiết xem [docs/report.md](docs/report.md).

## Kiến trúc ConvNeXt (tham khảo)

> Vẽ bằng **Mermaid** (code markdown — tự render thành hình trên GitHub / VS Code
> Markdown Preview, không cần file ảnh).

```mermaid
flowchart LR
    IN["Ảnh vào<br/>224×224×3"] --> STEM["Stem<br/>Conv 4×4, s=4<br/>56×56×96"]
    STEM --> S1["Stage 1<br/>3× Block<br/>56×56×96"]
    S1 --> D1["Downsample<br/>Conv 2×2, s=2<br/>28×28×192"]
    D1 --> S2["Stage 2<br/>3× Block<br/>28×28×192"]
    S2 --> D2["Downsample<br/>Conv 2×2, s=2<br/>14×14×384"]
    D2 --> S3["Stage 3<br/>9× Block<br/>14×14×384"]
    S3 --> D3["Downsample<br/>Conv 2×2, s=2<br/>7×7×768"]
    D3 --> S4["Stage 4<br/>3× Block<br/>7×7×768"]
    S4 --> HEAD["Head<br/>Global Avg Pool + FC<br/>5 lớp view"]

    classDef gray fill:#4A4A4A,color:#fff,stroke:#333
    classDef stem fill:#2E5A88,color:#fff,stroke:#333
    classDef stage fill:#3C8DBC,color:#fff,stroke:#333
    classDef down fill:#E08A2B,color:#fff,stroke:#333
    classDef head fill:#8E44AD,color:#fff,stroke:#333
    class IN gray
    class STEM stem
    class S1,S2,S3,S4 stage
    class D1,D2,D3 down
    class HEAD head
```

**Bên trong một ConvNeXt Block** (inverted bottleneck + residual):

```mermaid
flowchart LR
    X["x (H×W×C)"] --> DW["Depthwise Conv 7×7"]
    DW --> LN["LayerNorm"]
    LN --> P1["Pointwise 1×1<br/>C → 4C"]
    P1 --> GA["GELU"]
    GA --> P2["Pointwise 1×1<br/>4C → C"]
    P2 --> LS["Layer Scale"]
    LS --> DP["DropPath"]
    DP --> ADD(("＋"))
    X -.->|skip| ADD
```

## Cấu trúc thư mục

```text
├── train.py                 # lệnh huấn luyện
├── evaluate.py              # lệnh đánh giá
├── configs/default.yaml     # toàn bộ siêu tham số
├── src/
│   ├── config.py            # đọc cấu hình YAML
│   ├── preprocess.py        # che UI, cắt ROI Doppler, augmentation
│   ├── data.py              # đọc dataset, DataLoader
│   ├── model.py             # MultiExitConvNeXt (3 exit + gate)
│   ├── losses.py            # Focal Loss, Self-KD + gate loss
│   ├── train.py             # huấn luyện
│   ├── evaluate.py          # đánh giá trên tập test
│   └── plots.py             # đồ thị hội tụ, xem thử ảnh tiền xử lý
├── scripts/train.sh         # huấn luyện + đánh giá bằng một lệnh
├── notebooks/
│   ├── main.ipynb           # notebook chính, gốc của src/
│   └── archive/             # các thí nghiệm cũ
├── deploy/jetson_nano/      # đo độ trễ TensorRT trên Jetson Nano
└── docs/                    # báo cáo, slide
```

## Huấn luyện trên Linux

**1. Cài đặt** (Python ≥ 3.10):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # phải in True
```

**2. Chuẩn bị dữ liệu.** Nhãn lấy theo tên thư mục chứa ảnh:

```text
<data_dir>/
├── train/  Aorta/  Flows/  Other/  V sign/  X sign/
├── valid/  ...
└── test/   ...
```

Kiểm tra bước tiền xử lý (lưu ảnh vào `outputs/preprocess_samples.png`):

```bash
python -m src.plots --data_dir <data_dir>
```

**3. Huấn luyện** (chạy từ thư mục gốc của repo):

```bash
python train.py \
    --data_dir "/duong/dan/my_dataset" \
    --output_dir "/duong/dan/checkpoints" \
    --batch_size 16 \
    --epochs 100
```

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `--data_dir` | thư mục dữ liệu, chứa `train/`, `valid/`, `test/` | `data/FEFT` |
| `--output_dir` | nơi lưu checkpoint và kết quả, tự tạo nếu chưa có | `outputs/default` |
| `--batch_size` | số ảnh mỗi batch, giảm nếu thiếu VRAM | `32` |
| `--epochs` | số epoch, phải lớn hơn `--save_after_epoch` | `30` |
| `--save_after_epoch` | chỉ lưu best model sau epoch này | `15` |
| `--lr` | learning rate | `1e-4` |
| `--seeds` | một hoặc nhiều seed, ví dụ `--seeds 42 100 2024` | `42` |
| `--num_workers` | số tiến trình đọc dữ liệu | `4` |
| `--zoom_roi` / `--no-zoom_roi` | bật/tắt phóng to vùng tim ở nửa phải | bật |
| `--config` | file cấu hình YAML | `configs/default.yaml` |

Tham số không truyền sẽ lấy từ file cấu hình.

**4. Đánh giá trên tập test** (`--run_dir` là `--output_dir` lúc huấn luyện):

```bash
python evaluate.py --run_dir "/duong/dan/checkpoints"
```

**Huấn luyện rồi đánh giá bằng một lệnh**, có lưu log:

```bash
OUTPUT_DIR="/duong/dan/checkpoints" bash scripts/train.sh "/duong/dan/my_dataset" --batch_size 16 --epochs 100

# Chạy nền qua SSH, log ở outputs/default/train.log
nohup bash scripts/train.sh "/duong/dan/my_dataset" > /dev/null 2>&1 &
```

Các siêu tham số khác nằm trong `configs/default.yaml`.
Lần chạy đầu cần mạng để tải trọng số ConvNeXt-Tiny pretrained (109 MB).

**Kết quả** trong thư mục output:

| File | Nội dung |
|---|---|
| `best_model_seed_*.pt` | trọng số tốt nhất theo W-F1 trên tập valid (chỉ xét sau epoch 15) |
| `history_seed_*.json`, `curves_seed_*.png` | chỉ số từng epoch và đồ thị |
| `seeds_summary.csv` | xếp hạng các seed |
| `test_metrics_seed_*.csv` | kết quả test: từng exit và thoát sớm theo ngưỡng gate |
| `focus_errors_seed_*.csv` | ảnh `X sign` bị Exit 3 đoán sai |
| `config.yaml`, `train.log`, `eval.log` | cấu hình đã dùng và log |
