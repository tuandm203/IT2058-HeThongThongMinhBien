#!/bin/bash
# Đánh giá các checkpoint đã có trên tập test, chạy bằng SLURM. Không huấn luyện lại.
#
#   sbatch run_evaluate.sh                          # đánh giá outputs/5seeds_40ep
#   sbatch run_evaluate.sh 5seeds_40ep --seeds 42   # chỉ một seed
#
# Tham số đầu là tên lần chạy trong outputs/, phần còn lại chuyển nguyên cho evaluate.py.
#SBATCH --job-name=feft_eval
#SBATCH --output=/datastore/thienntb/projects/tuandm/IT2058-HeThongThongMinhBien/%x_%j.out
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=04:00:00

# Dừng ngay khi có lệnh lỗi
set -eo pipefail

MY_ID="tuandm"
PROJECT_DIR="/datastore/thienntb/projects/$MY_ID/IT2058-HeThongThongMinhBien"
# Dùng môi trường đang bật lúc gõ sbatch, nếu không có thì lấy đường dẫn mặc định
VENV_DIR="${VIRTUAL_ENV:-/datastore/thienntb/projects/$MY_ID/env/my_env}"

RUN_NAME="${1:-5seeds_40ep}"
shift || true   # không truyền tham số nào thì shift báo lỗi, bỏ qua
RUN_DIR="$PROJECT_DIR/outputs/$RUN_NAME"

# Chỉ làm việc trong outputs/ của project: tên lần chạy không được chứa đường dẫn
if [[ "$RUN_NAME" == */* || "$RUN_NAME" == .* || "$RUN_NAME" == -* ]]; then
    echo "LỖI: tên lần chạy không hợp lệ: '$RUN_NAME'. Ví dụ đúng: 5seeds_40ep"
    exit 1
fi
if [ ! -f "$RUN_DIR/config.yaml" ] || [ ! -f "$RUN_DIR/seeds_summary.csv" ]; then
    echo "LỖI: $RUN_DIR thiếu config.yaml hoặc seeds_summary.csv"
    exit 1
fi

export PYTHONUNBUFFERED=1   # ghi log ngay, không đợi đầy buffer
export PYTHONUTF8=1         # log có tiếng Việt

source "$VENV_DIR/bin/activate"
cd "$PROJECT_DIR"

echo "BẮT ĐẦU JOB $SLURM_JOB_ID TRÊN NODE $SLURMD_NODENAME: $(date)"
echo "Đánh giá: $RUN_DIR | Tham số: $*"
nvidia-smi
# Báo lỗi sớm thay vì âm thầm chạy bằng CPU
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch không nhận GPU'; print('GPU:', torch.cuda.get_device_name(0))"

# Ghi ra log riêng, giữ nguyên eval.log của lần huấn luyện
python evaluate.py --run_dir "$RUN_DIR" "$@" 2>&1 | tee "$RUN_DIR/eval_entropy.log"

echo "HOÀN THÀNH: $(date)"
