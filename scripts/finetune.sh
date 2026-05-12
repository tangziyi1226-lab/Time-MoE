#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
用法:
  bash scripts/finetune_record3_front80.sh [参数]

参数:
  --conda_env NAME            使用的 conda 环境名（默认: time；置空则用当前 python）
  --require_gpu BOOL          是否要求必须检测到 GPU（默认: true）
  --data_csv PATH             CSV 数据路径（默认: datasets/Record_3.csv）
  --model_path PATH           基础模型（默认: Maple728/TimeMoE-50M）
  --use_window_norm BOOL      是否使用窗口归一化: true/false（默认: true）
  --input_length INT          输入长度（默认: 1024）
  --output_length INT         输出长度（默认: 0）
  --stride INT                滑窗步长（默认: 为空，走框架默认）
  --data_range A:B            数据范围（比例），例如 0:0.8（默认: 0:0.8）
  --num_variables INT         使用前 N 个变量（默认: 10）
  --output_dir PATH           模型输出根目录（默认: logs/finetune_record3_50m）
  --run_name STR              本次训练 run 名称（默认: auto_时间戳）
  --timestamp_subdir BOOL     是否自动创建时间戳子目录（默认: true）
  --run_log_file PATH         终端输出日志文件（默认: <output_dir>/terminal_output.log）
  --prepared_data PATH        预处理后的 jsonl 保存路径（默认: datasets/prepared/record3_train.jsonl）
  --micro_batch_size INT      单卡 batch（默认: 16）
  --global_batch_size INT     全局 batch（默认: 64）
  --num_train_epochs FLOAT    训练轮数（默认: 1）
  --learning_rate FLOAT       学习率（默认: 1e-4）
  --attn_implementation STR   注意力实现: auto/eager/flash_attention_2（默认: eager）
  --show_progress BOOL        是否显示模型/训练进度条（默认: true）
  --save_strategy STR         checkpoint 保存策略: steps/epoch/no（默认: steps）
  --save_steps INT            steps 策略下每多少步保存（默认: 200）
  --save_total_limit INT      最多保留多少 checkpoint（默认: 10）
  --logging_steps INT         每多少步打印日志（默认: 10）
  --precision STR             精度: fp32/fp16/bf16（默认: bf16）
  --port INT                  分布式端口（默认: 9899）
  --dataloader_num_workers N  dataloader workers（默认: 4）
  --help                      显示本帮助

示例:
  bash scripts/finetune_record3_front80.sh \
    --model_path Maple728/TimeMoE-50M \
    --use_window_norm true \
    --input_length 512 \
    --output_length 96 \
    --stride 64 \
    --data_range 0:0.8
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATA_CSV="${PROJECT_ROOT}/datasets/Record_3.csv"
MODEL_PATH="Maple728/TimeMoE-50M"
CONDA_ENV="time"
REQUIRE_GPU="true"
USE_WINDOW_NORM="true"
INPUT_LENGTH=1024
OUTPUT_LENGTH=0
STRIDE=""
DATA_RANGE="0:0.8"
NUM_VARIABLES=10
OUTPUT_DIR="${PROJECT_ROOT}/logs/finetune_record3_50m"
RUN_NAME=""
TIMESTAMP_SUBDIR="true"
RUN_LOG_FILE=""
PREPARED_DATA="${PROJECT_ROOT}/datasets/prepared/record3_train.jsonl"
MICRO_BATCH_SIZE=16
GLOBAL_BATCH_SIZE=64
NUM_TRAIN_EPOCHS=1
LEARNING_RATE="1e-4"
ATTN_IMPLEMENTATION="eager"
SHOW_PROGRESS="true"
SAVE_STRATEGY="steps"
SAVE_STEPS=200
SAVE_TOTAL_LIMIT=10
LOGGING_STEPS=10
PRECISION="bf16"
PORT=9899
DATALOADER_NUM_WORKERS=4

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data_csv)
      DATA_CSV="$2"; shift 2 ;;
    --conda_env)
      CONDA_ENV="$2"; shift 2 ;;
    --require_gpu)
      REQUIRE_GPU="$2"; shift 2 ;;
    --model_path)
      MODEL_PATH="$2"; shift 2 ;;
    --use_window_norm)
      USE_WINDOW_NORM="$2"; shift 2 ;;
    --input_length)
      INPUT_LENGTH="$2"; shift 2 ;;
    --output_length)
      OUTPUT_LENGTH="$2"; shift 2 ;;
    --stride)
      STRIDE="$2"; shift 2 ;;
    --data_range)
      DATA_RANGE="$2"; shift 2 ;;
    --num_variables)
      NUM_VARIABLES="$2"; shift 2 ;;
    --output_dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    --run_name)
      RUN_NAME="$2"; shift 2 ;;
    --timestamp_subdir)
      TIMESTAMP_SUBDIR="$2"; shift 2 ;;
    --run_log_file)
      RUN_LOG_FILE="$2"; shift 2 ;;
    --prepared_data)
      PREPARED_DATA="$2"; shift 2 ;;
    --micro_batch_size)
      MICRO_BATCH_SIZE="$2"; shift 2 ;;
    --global_batch_size)
      GLOBAL_BATCH_SIZE="$2"; shift 2 ;;
    --num_train_epochs)
      NUM_TRAIN_EPOCHS="$2"; shift 2 ;;
    --learning_rate)
      LEARNING_RATE="$2"; shift 2 ;;
    --attn_implementation)
      ATTN_IMPLEMENTATION="$2"; shift 2 ;;
    --show_progress)
      SHOW_PROGRESS="$2"; shift 2 ;;
    --save_strategy)
      SAVE_STRATEGY="$2"; shift 2 ;;
    --save_steps)
      SAVE_STEPS="$2"; shift 2 ;;
    --save_total_limit)
      SAVE_TOTAL_LIMIT="$2"; shift 2 ;;
    --logging_steps)
      LOGGING_STEPS="$2"; shift 2 ;;
    --precision)
      PRECISION="$2"; shift 2 ;;
    --port)
      PORT="$2"; shift 2 ;;
    --dataloader_num_workers)
      DATALOADER_NUM_WORKERS="$2"; shift 2 ;;
    --help|-h)
      usage; exit 0 ;;
    *)
      echo "未知参数: $1" >&2
      usage
      exit 1 ;;
  esac
done

if [[ -n "${CONDA_ENV}" ]]; then
  if ! command -v conda >/dev/null 2>&1; then
    echo "未找到 conda，请先安装 conda 或设置 --conda_env \"\"" >&2
    exit 1
  fi
  # --no-capture-output 保证实时输出进度条/日志
  PYTHON_CMD=(conda run --no-capture-output -n "${CONDA_ENV}" python)
else
  PYTHON_CMD=(python)
fi

if [[ "${REQUIRE_GPU,,}" == "true" || "${REQUIRE_GPU}" == "1" || "${REQUIRE_GPU,,}" == "yes" ]]; then
  if ! "${PYTHON_CMD[@]}" - <<'PY'
import sys
import torch
sys.exit(0 if torch.cuda.is_available() else 1)
PY
  then
    echo "错误: 当前环境未检测到可用 GPU，已停止训练（require_gpu=true）。" >&2
    echo "请确认使用非沙箱模式运行，并检查 CUDA 驱动与 PyTorch 环境。" >&2
    exit 1
  fi
fi

mkdir -p "${PROJECT_ROOT}/logs"
mkdir -p "$(dirname "${PREPARED_DATA}")"

if [[ "${TIMESTAMP_SUBDIR,,}" == "true" || "${TIMESTAMP_SUBDIR}" == "1" || "${TIMESTAMP_SUBDIR,,}" == "yes" ]]; then
  if [[ -z "${RUN_NAME}" ]]; then
    RUN_NAME="auto_$(date +%Y%m%d_%H%M%S)"
  fi
  FINAL_OUTPUT_DIR="${OUTPUT_DIR%/}/${RUN_NAME}"
else
  FINAL_OUTPUT_DIR="${OUTPUT_DIR}"
fi
mkdir -p "${FINAL_OUTPUT_DIR}"

if [[ -z "${RUN_LOG_FILE}" ]]; then
  RUN_LOG_FILE="${FINAL_OUTPUT_DIR}/terminal_output.log"
fi
mkdir -p "$(dirname "${RUN_LOG_FILE}")"

# 同时输出到终端和日志文件
exec > >(tee -a "${RUN_LOG_FILE}") 2>&1
echo "日志文件: ${RUN_LOG_FILE}"
echo "===== run start: $(date '+%Y-%m-%d %H:%M:%S') ====="

if [[ "${SHOW_PROGRESS,,}" == "true" || "${SHOW_PROGRESS}" == "1" || "${SHOW_PROGRESS,,}" == "yes" ]]; then
  export HF_HUB_DISABLE_PROGRESS_BARS=0
  DISABLE_TQDM_FLAG=0
else
  export HF_HUB_DISABLE_PROGRESS_BARS=1
  DISABLE_TQDM_FLAG=1
fi

echo "[1/2] 预处理 CSV -> jsonl"
"${PYTHON_CMD[@]}" - "${DATA_CSV}" "${PREPARED_DATA}" "${DATA_RANGE}" "${NUM_VARIABLES}" <<'PY'
import csv
import json
import math
import os
import sys

data_csv, out_jsonl, data_range, num_variables = sys.argv[1:5]
num_variables = int(num_variables)

if ":" not in data_range:
    raise ValueError(f"data_range 格式错误: {data_range}, 期望 A:B")

start_str, end_str = data_range.split(":", 1)
start_ratio = float(start_str)
end_ratio = float(end_str)
if not (0.0 <= start_ratio < end_ratio <= 1.0):
    raise ValueError(f"data_range 超出范围: {data_range}, 期望 0<=A<B<=1")

with open(data_csv, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.reader(f)
    rows = list(reader)

if not rows:
    raise ValueError(f"空文件: {data_csv}")

def _is_float(x: str) -> bool:
    try:
        float(x)
        return True
    except Exception:
        return False

first_row = rows[0]
has_header = not all(_is_float(c.strip()) for c in first_row[:num_variables])
if has_header:
    headers = first_row
    raw_rows = rows[1:]
else:
    headers = [f"var_{i}" for i in range(len(first_row))]
    raw_rows = rows

if len(headers) < num_variables:
    raise ValueError(f"列数不足: 实际 {len(headers)} < 需要 {num_variables}")

valid_rows = []
for row in raw_rows:
    if len(row) < num_variables:
        continue
    try:
        valid_rows.append([float(row[i].strip()) for i in range(num_variables)])
    except Exception:
        continue

if not valid_rows:
    raise ValueError("没有可用的数值行，请检查 CSV 内容")

total_rows = len(valid_rows)
start_idx = int(math.floor(total_rows * start_ratio))
end_idx = int(math.floor(total_rows * end_ratio))
end_idx = max(end_idx, start_idx + 1)
end_idx = min(end_idx, total_rows)

selected = valid_rows[start_idx:end_idx]
if not selected:
    raise ValueError(
        f"切片后数据为空，total={total_rows}, start={start_idx}, end={end_idx}"
    )

records = []
for col_idx in range(num_variables):
    seq = [row[col_idx] for row in selected]
    mean_val = sum(seq) / len(seq)
    var_val = sum((x - mean_val) ** 2 for x in seq) / len(seq)
    std_val = var_val ** 0.5
    records.append(
        {
            "id": headers[col_idx],
            "sequence": seq,
            "meta": {"mean": mean_val, "std": std_val},
        }
    )

os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
with open(out_jsonl, "w", encoding="utf-8") as f:
    for obj in records:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

print(
    f"Saved {len(records)} 条序列到 {out_jsonl}; "
    f"rows={len(selected)} (from {start_idx} to {end_idx}, total={total_rows})"
)
PY

if [[ "${USE_WINDOW_NORM,,}" == "true" || "${USE_WINDOW_NORM}" == "1" || "${USE_WINDOW_NORM,,}" == "yes" ]]; then
  NORMALIZATION_METHOD="zero"
else
  NORMALIZATION_METHOD="none"
fi

echo "输出目录: ${FINAL_OUTPUT_DIR}"
echo "checkpoint策略: strategy=${SAVE_STRATEGY}, save_steps=${SAVE_STEPS}, save_total_limit=${SAVE_TOTAL_LIMIT}"
if [[ -n "${CONDA_ENV}" ]]; then
  echo "运行环境: conda ${CONDA_ENV}"
else
  echo "运行环境: 当前 shell python"
fi
echo "进度条: show_progress=${SHOW_PROGRESS}"

echo "[2/2] 启动微调"
CMD=(
  "${PYTHON_CMD[@]}" "${PROJECT_ROOT}/torch_dist_run.py" "${PROJECT_ROOT}/main.py"
  --port "${PORT}"
  --data_path "${PREPARED_DATA}"
  --model_path "${MODEL_PATH}"
  --output_path "${FINAL_OUTPUT_DIR}"
  --max_length "${INPUT_LENGTH}"
  --prediction_length "${OUTPUT_LENGTH}"
  --normalization_method "${NORMALIZATION_METHOD}"
  --micro_batch_size "${MICRO_BATCH_SIZE}"
  --global_batch_size "${GLOBAL_BATCH_SIZE}"
  --num_train_epochs "${NUM_TRAIN_EPOCHS}"
  --learning_rate "${LEARNING_RATE}"
  --attn_implementation "${ATTN_IMPLEMENTATION}"
  --save_strategy "${SAVE_STRATEGY}"
  --save_steps "${SAVE_STEPS}"
  --save_total_limit "${SAVE_TOTAL_LIMIT}"
  --logging_steps "${LOGGING_STEPS}"
  --precision "${PRECISION}"
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"
)

if [[ -n "${STRIDE}" ]]; then
  CMD+=(--stride "${STRIDE}")
fi
if [[ "${DISABLE_TQDM_FLAG}" -eq 1 ]]; then
  CMD+=(--disable_tqdm)
fi

echo "执行命令: ${CMD[*]}"
"${CMD[@]}"
