#!/usr/bin/env bash
# Huấn luyện rồi đánh giá trên tập test. Log được lưu cùng kết quả.
#   bash scripts/train.sh <data_dir> [tham số khác của src.train...]
# Đổi nơi lưu kết quả bằng biến môi trường:
#   OUTPUT_DIR=outputs/exp1 bash scripts/train.sh <data_dir> --seeds 42 100
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Cách dùng: [OUTPUT_DIR=...] bash scripts/train.sh <data_dir> [tham số khác...]" >&2
    exit 1
fi
DATA_DIR="$(realpath "$1")"
shift

cd "$(dirname "$0")/.."
OUTPUT_DIR="${OUTPUT_DIR:-outputs/default}"
mkdir -p "$OUTPUT_DIR"

python -u -m src.train --data-dir "$DATA_DIR" --output-dir "$OUTPUT_DIR" "$@" 2>&1 | tee "$OUTPUT_DIR/train.log"
python -u -m src.evaluate --run-dir "$OUTPUT_DIR" 2>&1 | tee "$OUTPUT_DIR/eval.log"
