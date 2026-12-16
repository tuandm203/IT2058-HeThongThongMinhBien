#!/bin/bash
# Huấn luyện rồi đánh giá trên tập test, chạy bằng SLURM.
#
#   sbatch run_train.sh      # train thật: 5 seed, mỗi seed 40 epoch -> outputs/5seeds_40ep
#   sbatch run_train.sh ablation_no_kd        # đối chứng B: tắt KD, giữ 3 exit
#   sbatch run_train.sh ablation_single_exit  # đối chứng C: chỉ Exit 3, không KD, không gate
#   sbatch run_train.sh smoke --batch_size 16 --epochs 2 --save_after_epoch 1   # chạy thử
#
# Tham số đầu là tên lần chạy, phần còn lại chuyển nguyên cho train.py.
# Log của job nằm ngay thư mục gốc của repo: SLURM không tự tạo thư mục log,
# trỏ vào thư mục chưa có thì job chết ngay mà không để lại log.
#SBATCH --job-name=feft_train
#SBATCH --output=/datastore/thienntb/projects/tuandm/IT2058-HeThongThongMinhBien/%x_%j.out
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=72:00:00

# Dừng ngay khi có lệnh lỗi, để không đánh giá khi huấn luyện thất bại
set -eo pipefail

MY_ID="tuandm"
PROJECT_DIR="/datastore/thienntb/projects/$MY_ID/IT2058-HeThongThongMinhBien"
DATA_DIR="/datastore/thienntb/datasets/$MY_ID/FFF"
# Dùng môi trường đang bật lúc gõ sbatch, nếu không có thì lấy đường dẫn mặc định
VENV_DIR="${VIRTUAL_ENV:-/datastore/thienntb/projects/$MY_ID/env/my_env}"

# Cấu hình chung của bản chính và hai bản đối chứng, để chỉ khác nhau đúng phần cần so
COMMON="--batch_size 16 --epochs 40 --seeds 42 100 2024 777 999"
RUN_NAME="${1:-5seeds_40ep}"
[ $# -gt 0 ] && shift
# Tham số gõ thêm đứng sau nên được ưu tiên, vd: ablation_no_kd --seeds 42
case "$RUN_NAME" in
    5seeds_40ep)          set -- $COMMON "$@" ;;
    ablation_no_kd)       set -- $COMMON --max_lambda_kd 0 "$@" ;;
    ablation_single_exit) set -- $COMMON --max_lambda_kd 0 --exit_weights 0 0 1 --val_f1_weights 0 0 1 "$@" ;;
esac
OUTPUT_DIR="$PROJECT_DIR/outputs/$RUN_NAME"

export PYTHONUNBUFFERED=1   # ghi log ngay, không đợi đầy buffer
export PYTHONUTF8=1         # log có tiếng Việt

source "$VENV_DIR/bin/activate"
cd "$PROJECT_DIR"
mkdir -p "$OUTPUT_DIR"

echo "BẮT ĐẦU JOB $SLURM_JOB_ID TRÊN NODE $SLURMD_NODENAME: $(date)"
echo "Output: $OUTPUT_DIR | Tham số: $*"
nvidia-smi
# Báo lỗi sớm thay vì âm thầm huấn luyện bằng CPU
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch không nhận GPU'; print('GPU:', torch.cuda.get_device_name(0))"

python train.py --data_dir "$DATA_DIR" --output_dir "$OUTPUT_DIR" "$@" 2>&1 | tee "$OUTPUT_DIR/train.log"
python evaluate.py --run_dir "$OUTPUT_DIR" 2>&1 | tee "$OUTPUT_DIR/eval.log"

echo "HOÀN THÀNH: $(date)"
