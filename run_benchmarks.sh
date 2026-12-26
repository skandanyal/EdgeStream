#!/usr/bin/env bash
set -euo pipefail

cd /home/skandan-c-y/CLionProjects/EdgeStream

BIN="./cmake-build-release/main"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="benchmark_results_${STAMP}.log"
JSON_FILE="benchmark_results_${STAMP}.json"

# Back up and always restore original config.yaml + write JSON on exit
cp config.yaml config.yaml.bak
cleanup_and_export() {
  mv -f config.yaml.bak config.yaml
  write_json || true
}
trap cleanup_and_export EXIT

# Add your 3rd v1 video path to this list
VIDEOS=(
  "assets/traffic2_30fps.mp4"
  "assets/2cats_30fps.mp4"
  # "assets/your_third_video.mp4"
)

# Format: "model_path|onnx_fallback|architecture|backend|tracker_algo|label"
BENCHMARKS=(
  "models/yolov8n_fp16.engine|models/yolov8n.onnx|YOLO|ENGINE|BYTETRACK|YOLOv8n_TRT_FP16_ByteTrack"
  "models/yolov8s_fp16.engine|models/yolov8s.onnx|YOLO|ENGINE|BYTETRACK|YOLOv8s_TRT_FP16_ByteTrack"
  "models/rtdetr-l_fp16.engine|models/rtdetr-l.onnx|RTDETR|ENGINE|BYTETRACK|RTDETR-l_TRT_FP16_ByteTrack"
  "models/yolov8n_fp16.engine|models/yolov8n.onnx|YOLO|ENGINE|IOU|YOLOv8n_TRT_FP16_IOU"
  "models/yolov8n_f16.onnx|models/yolov8n_f16.onnx|YOLO|CUDA|BYTETRACK|YOLOv8n_ONNX_CUDA_FP16"
  "models/yolov8n.onnx|models/yolov8n.onnx|YOLO|CUDA|BYTETRACK|YOLOv8n_ONNX_CUDA_FP32"
  "models/yolov8s.onnx|models/yolov8s.onnx|YOLO|CUDA|BYTETRACK|YOLOv8s_ONNX_CUDA_FP32"
  "models/rtdetr-l.onnx|models/rtdetr-l.onnx|RTDETR|CUDA|BYTETRACK|RTDETR-l_ONNX_CUDA_FP32"
  "models/yolov8n.onnx|models/yolov8n.onnx|YOLO|CPU|BYTETRACK|YOLOv8n_CPU_FP32"
  "models/yolov8n_int8.onnx|models/yolov8n_int8.onnx|YOLO|CPU|BYTETRACK|YOLOv8n_CPU_INT8"
  "models/yolov8s.onnx|models/yolov8s.onnx|YOLO|CPU|BYTETRACK|YOLOv8s_CPU_FP32"
)

update_config() {
  local model_path="$1"
  local onnx_path="$2"
  local arch="$3"
  local backend="$4"
  local tracker="$5"

  python3 - "$model_path" "$onnx_path" "$arch" "$backend" "$tracker" <<'PY'
import sys

model_path, onnx_path, arch, backend, tracker = sys.argv[1:6]
lines = open("config.yaml.bak", "r").readlines()
section = None
out = []

for line in lines:
    stripped = line.strip()
    if stripped and not stripped.startswith("#") and not line.startswith(" ") and stripped.endswith(":"):
        section = stripped[:-1]
    elif section == "model":
        if stripped.startswith("path:"):
            line = f'  path: "{model_path}"\n'
        elif stripped.startswith("onnx_path:"):
            line = f'  onnx_path: "{onnx_path}"\n'
        elif stripped.startswith("architecture:"):
            line = f'  architecture: "{arch}"\n'
        elif stripped.startswith("backend:"):
            line = f'  backend: "{backend}"\n'
    elif section == "tracker_configs":
        if stripped.startswith("algorithm:"):
            line = f'  algorithm: "{tracker}"\n'
    out.append(line)

with open("config.yaml", "w") as f:
    f.writelines(out)
PY
}

write_json() {
  python3 - "$LOG_FILE" "$JSON_FILE" <<'PY'
import json
import re
import sys
from datetime import datetime, timezone

log_path, json_path = sys.argv[1:3]
text = open(log_path, "r", errors="replace").read()

run_header_re = re.compile(
    r"^>>> RUN: (?P<label>\S+) \| VIDEO: (?P<video>\S+) \| MODE: (?P<mode>\S+) "
    r"\| MODEL: (?P<model>\S+) \| ARCH: (?P<arch>\S+) \| BACKEND: (?P<backend>\S+) \| TRACKER: (?P<tracker>\S+)$"
)

def parse_float(pattern, block):
    m = re.search(pattern, block)
    return float(m.group(1)) if m else None

def parse_int(pattern, block):
    m = re.search(pattern, block)
    return int(m.group(1)) if m else None

runs = []
chunks = re.split(r"(?=^>>> RUN: )", text, flags=re.MULTILINE)
for chunk in chunks:
    first_line = chunk.splitlines()[0] if chunk.splitlines() else ""
    m = run_header_re.match(first_line)
    if not m:
        continue
    elapsed = parse_float(r"Elapsed Time:\s+([0-9.]+)\s+s", chunk)
    if elapsed is None:
        continue

    active_backend_match = re.search(r"\[INFO\] Inference Backend:\s*(.+)", chunk)
    runs.append({
        "label": m.group("label"),
        "video": m.group("video"),
        "mode": m.group("mode").lstrip("-"),
        "model_path": m.group("model"),
        "architecture": m.group("arch"),
        "configured_backend": m.group("backend"),
        "active_backend": active_backend_match.group(1).strip() if active_backend_match else None,
        "tracker": m.group("tracker"),
        "elapsed_time_sec": elapsed,
        "average_fps": parse_float(r"Average Throughput:\s+([0-9.]+)\s+FPS", chunk),
        "peak_fps": parse_float(r"Peak Throughput:\s+([0-9.]+)\s+FPS", chunk),
        "average_queue_depth": parse_float(r"Average Queue Depth:\s+([0-9.]+)\s+frames", chunk),
        "max_queue_depth": parse_int(r"Max Queue Depth:\s+([0-9]+)\s+frames", chunk),
        "total_dropped_frames": parse_int(r"Total Dropped:\s+([0-9]+)\s+frames", chunk),
        "thread_exit_latency_ms": parse_float(r"Thread Exit Latency:\s+([0-9.]+)\s+ms", chunk),
    })

payload = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "log_file": log_path,
    "total_runs": len(runs),
    "runs": runs,
}

with open(json_path, "w") as f:
    json.dump(payload, f, indent=2)
PY
}

echo "EdgeStream v2 Benchmark Suite - $(date)" | tee "$LOG_FILE"

for video in "${VIDEOS[@]}"; do
  if [[ ! -f "$video" ]]; then
    echo "[SKIP] Missing video: $video" | tee -a "$LOG_FILE"
    continue
  fi

  for entry in "${BENCHMARKS[@]}"; do
    IFS='|' read -r model_path onnx_path arch backend tracker label <<< "$entry"
    if [[ ! -f "$model_path" ]]; then
      echo "[SKIP] Missing model: $model_path ($label)" | tee -a "$LOG_FILE"
      continue
    fi

    update_config "$model_path" "$onnx_path" "$arch" "$backend" "$tracker"

    for mode in "--uncapped" "--paced"; do
      echo "" | tee -a "$LOG_FILE"
      echo ">>> RUN: $label | VIDEO: $video | MODE: $mode | MODEL: $model_path | ARCH: $arch | BACKEND: $backend | TRACKER: $tracker" | tee -a "$LOG_FILE"
      "$BIN" "$video" "$mode" --headless 2>&1 | tee -a "$LOG_FILE"
      write_json
    done
  done
done

write_json
cat "$JSON_FILE"

echo ""
echo "Saved raw log to:  $LOG_FILE"
echo "Saved JSON to:     $JSON_FILE"
