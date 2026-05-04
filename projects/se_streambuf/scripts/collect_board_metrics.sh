#!/bin/bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/home/ubuntu/yolov2_single_se}"
APP_DIR="${APP_DIR:-$WORKSPACE/linux_app}"
APP_NAME="${APP_NAME:-yolov2_single_se_accel}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$WORKSPACE/weights/single_se_int16}"
CFG="${CFG:-$WORKSPACE/config/yolov2_single_se.cfg}"
LABELS="${LABELS:-$WORKSPACE/config/coco.names}"
IMAGE="${IMAGE:-/home/ubuntu/test_images/dog.jpg}"
RUNS_DIR="${RUNS_DIR:-$WORKSPACE/metrics}"
TAG="${TAG:-$(date +%Y%m%d_%H%M%S)}"
VERBOSE="${VERBOSE:-1}"
NO_DUMP="${NO_DUMP:-0}"
LOAD_APP="${LOAD_APP:-1}"
SUDO_PASSWORD="${SUDO_PASSWORD:-}"

UDMABUF0_BYTES="${UDMABUF0_BYTES:-134217728}"
UDMABUF1_BYTES="${UDMABUF1_BYTES:-1048576}"
UDMABUF2_BYTES="${UDMABUF2_BYTES:-33554432}"

LOG="$RUNS_DIR/${TAG}.log"
SUMMARY_JSON="$RUNS_DIR/${TAG}.summary.json"
SUMMARY_TXT="$RUNS_DIR/${TAG}.summary.txt"

mkdir -p "$RUNS_DIR"

metric() {
  local key="$1"
  local value="$2"
  echo "BOARD_METRIC ${key}=${value}" | tee -a "$SUMMARY_TXT" "$LOG"
}

file_metric() {
  local key="$1"
  local path="$2"
  if [[ -f "$path" ]]; then
    metric "$key" "$(stat -c %s "$path")"
  fi
}

run_sudo() {
  if [[ -n "$SUDO_PASSWORD" ]]; then
    printf '%s\n' "$SUDO_PASSWORD" | sudo -S -p "" "$@"
  else
    sudo "$@"
  fi
}

sum_existing_files() {
  local total=0
  local path
  for path in "$@"; do
    if [[ -f "$path" ]]; then
      total=$((total + $(stat -c %s "$path")))
    fi
  done
  echo "$total"
}

: > "$SUMMARY_TXT"
: > "$LOG"
metric run_tag "$TAG"
metric workspace "$WORKSPACE"
metric app_name "$APP_NAME"
metric weights_dir "$WEIGHTS_DIR"
metric cfg "$CFG"
metric labels "$LABELS"
metric image "$IMAGE"
metric no_dump "$NO_DUMP"

if [[ "$LOAD_APP" == "1" ]]; then
  echo "Loading FPGA app: $APP_NAME"
  run_sudo xmutil unloadapp 2>/dev/null || true
  run_sudo xmutil loadapp "$APP_NAME"
fi

echo "Configuring udmabuf..."
run_sudo rmmod u-dma-buf 2>/dev/null || true
run_sudo insmod /lib/modules/"$(uname -r)"/extra/u-dma-buf.ko \
  udmabuf0="$UDMABUF0_BYTES" \
  udmabuf1="$UDMABUF1_BYTES" \
  udmabuf2="$UDMABUF2_BYTES"
for n in 0 1 2; do
  if run_sudo sh -c "echo 1 > /sys/class/u-dma-buf/udmabuf${n}/sync_mode" 2>/dev/null; then
    metric "udmabuf${n}_sync_mode" "1"
  else
    metric "udmabuf${n}_sync_mode" "unsupported"
  fi
done

metric udmabuf0_bytes "$(cat /sys/class/u-dma-buf/udmabuf0/size)"
metric udmabuf1_bytes "$(cat /sys/class/u-dma-buf/udmabuf1/size)"
metric udmabuf2_bytes "$(cat /sys/class/u-dma-buf/udmabuf2/size)"
metric weights_dir_bytes "$(du -sb "$WEIGHTS_DIR" | awk '{print $1}')"

file_metric weights_reorg_int16_bytes "$WEIGHTS_DIR/weights_reorg_int16.bin"
file_metric bias_int16_bytes "$WEIGHTS_DIR/bias_int16.bin"
file_metric weight_int16_bytes "$WEIGHTS_DIR/weight_int16.bin"
file_metric weight_int16_q_bytes "$WEIGHTS_DIR/weight_int16_Q.bin"
file_metric bias_int16_q_bytes "$WEIGHTS_DIR/bias_int16_Q.bin"
file_metric iofm_q_bytes "$WEIGHTS_DIR/iofm_Q.bin"
file_metric se_weight_int16_bytes "$WEIGHTS_DIR/se_weight_int16.bin"
file_metric se_bias_int16_bytes "$WEIGHTS_DIR/se_bias_int16.bin"
file_metric se_q_int16_bytes "$WEIGHTS_DIR/se_q_int16.bin"

metric se_param_bytes "$(sum_existing_files \
  "$WEIGHTS_DIR/se_weight_int16.bin" \
  "$WEIGHTS_DIR/se_bias_int16.bin" \
  "$WEIGHTS_DIR/se_q_int16.bin")"

ENV_ARGS=("YOLO2_VERBOSE=$VERBOSE")
if [[ "$NO_DUMP" == "1" ]]; then
  ENV_ARGS+=("YOLO2_NO_DUMP=1")
fi

echo "Running inference..."
set +e
run_sudo env "${ENV_ARGS[@]}" \
  "$APP_DIR/yolo2_linux" \
  -w "$WEIGHTS_DIR" \
  -c "$CFG" \
  -l "$LABELS" \
  -i "$IMAGE" \
  -v "$VERBOSE" 2>&1 | tee -a "$LOG"
APP_RC=${PIPESTATUS[0]}
set -e

python3 - "$LOG" "$SUMMARY_JSON" <<'PY'
import json
import re
import sys
from pathlib import Path

log_path = Path(sys.argv[1])
summary_path = Path(sys.argv[2])
text = log_path.read_text(errors="replace")

summary = {
    "log_file": str(log_path),
    "board_metrics": {},
    "inference_times_ms": [],
    "layer_summary": {},
    "detections": {},
}

for line in text.splitlines():
    m = re.match(r"BOARD_METRIC\s+([^=]+)=(.*)", line.strip())
    if m:
        summary["board_metrics"][m.group(1)] = m.group(2)

summary["inference_times_ms"] = [
    float(v) for v in re.findall(r"inference time:\s*([\d.]+)\s*ms", text, flags=re.IGNORECASE)
]

m = re.search(r"Total measured layer time:\s*(\d+)\s*us\s*\(([\d.]+)\s*ms\)", text)
if m:
    summary["layer_summary"]["total_measured_us"] = int(m.group(1))
    summary["layer_summary"]["total_measured_ms"] = float(m.group(2))

m = re.search(
    r"Slowest layer:\s*(\d+)\s+\(([^)]+)\)\s+(.*?)=\s*(\d+)\s*us\s*\(([\d.]+)\s*ms,\s*([\d.]+)%\)",
    text,
)
if m:
    summary["layer_summary"]["slowest_layer"] = {
        "layer_index": int(m.group(1)),
        "layer_type": m.group(2),
        "description": m.group(3).strip(),
        "latency_us": int(m.group(4)),
        "latency_ms": float(m.group(5)),
        "percent": float(m.group(6)),
    }

top_layers = []
for m in re.finditer(
    r"#(\d+)\s+L(\d+)\s+(\w+)\s+(.*?)\s:\s*(\d+)\s*us\s*\(([\d.]+)\s*ms,\s*([\d.]+)%\)",
    text,
):
    top_layers.append({
        "rank": int(m.group(1)),
        "layer_index": int(m.group(2)),
        "layer_type": m.group(3),
        "description": m.group(4).strip(),
        "latency_us": int(m.group(5)),
        "latency_ms": float(m.group(6)),
        "percent": float(m.group(7)),
    })
if top_layers:
    summary["layer_summary"]["top_layers"] = top_layers

m = re.search(r"Total:\s*(\d+)\s+detections", text)
if m:
    summary["detections"]["count"] = int(m.group(1))

loaded_files = {}
for m in re.finditer(r"Loaded\s+(\S+):\s*(\d+)\s*bytes", text):
    loaded_files[m.group(1)] = int(m.group(2))
if loaded_files:
    summary["loaded_files"] = loaded_files

summary_path.write_text(json.dumps(summary, indent=2))
PY

echo "Saved log: $LOG"
echo "Saved summary: $SUMMARY_JSON"
exit "$APP_RC"
