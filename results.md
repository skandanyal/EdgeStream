# Benchmark Results

Empirical telemetry collected across dense (`traffic2_30fps.mp4`) and sparse (`2cats_30fps.mp4`) workloads across model architectures, backends, and precisions.

> **Note:** Models without explicit precision suffixes ran in full FP32 precision. Bounded queue capacity was capped at 50 frames across all runs.

---

### Workload 1: `traffic2_30fps.mp4` (Dense Multi-Vehicle Stream)

| Model                                       | Backend    | Precision |  Avg FPS  | Peak FPS | Avg Queue Depth | Dropped Frames | Elapsed Time (s) |
|:--------------------------------------------|:-----------|:----------|:---------:|:--------:|:---------------:|:--------------:|:----------------:|
| **YOLOv8n** (single threaded)               | GPU (CUDA) | FP16      | **30.23** |  44.38   |      3.13       |     **12**     |      44.16       |
| **YOLOv8n** (single threaded)               | GPU (CUDA) | FP32      | **30.08** |  41.77   |      3.69       |       34       |      43.42       |
| **YOLOv8s** (single threaded)               | GPU (CUDA) | FP32      | **29.48** |  33.77   |      14.58      |       16       |      44.46       |
| **YOLOv8n** (.engine, realtime_pacing=true) | GPU (CUDA) | FP16      | **34.85** |  50.23   |      38.72      |      1212      |      3.619       |
| **YOLOv8s** (.engine, realtime_pacing=true) | GPU (CUDA) | FP16      | **27.92** |  38.10   |      40.01      |      1187      |       4.31       |
| **YOLOv8n**                                 | CPU        | FP32      | **12.18** |  30.00   |      46.80      |      700       |      51.44       |
| **YOLOv8n**                                 | CPU        | INT8      | **10.08** |  30.00   |      47.18      |      801       |      52.19       |
| **YOLOv8s**                                 | CPU        | FP32      | **6.20**  |  30.00   |      45.58      |      987       |      55.15       |

---

### Workload 2: `2cats_30fps.mp4` (Sparse Dual-Entity Stream)

| Model                                       | Backend    | Precision |  Avg FPS  | Peak FPS | Avg Queue Depth | Dropped Frames | Elapsed Time (s) |
|:--------------------------------------------|:-----------|:----------|:---------:|:--------:|:---------------:|:--------------:|:----------------:|
| **YOLOv8n** (single threaded)               | GPU (CUDA) | FP16      | **30.77** |  47.72   |      3.83       |       19       |      30.73       |
| **YOLOv8n** (single threaded)               | GPU (CUDA) | FP32      | **30.55** |  44.16   |      4.27       |     **15**     |      30.92       |
| **YOLOv8s** (single threaded)               | GPU (CUDA) | FP32      | **30.11** |  36.07   |      9.67       |     **15**     |      31.04       |
| **YOLOv8n** (.engine, realtime_pacing=true) | GPU (CUDA) | FP16      | **38.36** |  54.85   |      40.03      |      818       |      4.585       |
| **YOLOv8s** (.engine, realtime_pacing=true) | GPU (CUDA) | FP16      | **30.83** |  39.24   |      36.86      |      849       |       3.24       |
| **YOLOv8n**                                 | CPU        | FP32      | **12.24** |  30.00   |      45.53      |      482       |      38.00       |
| **YOLOv8n**                                 | CPU        | INT8      | **10.31** |  30.00   |      45.42      |      550       |      38.55       |
| **YOLOv8s**                                 | CPU        | FP32      | **6.09**  |  30.00   |      44.05      |      695       |      41.86       |

---

### Consolidated Master Table

| Video Stream     | Model                                       | Backend    | Precision | Avg FPS | Peak FPS | Avg Queue | Dropped | Elapsed (s) |
|:-----------------|:--------------------------------------------|:-----------|:----------|:-------:|:--------:|:---------:|:-------:|:-----------:|
| `traffic2_30fps` | YOLOv8n (single threaded)                   | GPU (CUDA) | FP16      |  30.23  |  44.38   |   3.13    |   12    |    44.16    |
| `traffic2_30fps` | YOLOv8n (single threaded)                   | GPU (CUDA) | FP32      |  30.08  |  41.77   |   3.69    |   34    |    43.42    |
| `traffic2_30fps` | YOLOv8s (single threaded)                   | GPU (CUDA) | FP32      |  29.48  |  33.77   |   14.58   |   16    |    44.46    |
| `traffic2_30fps` | YOLOv8n (.engine, realtime_pacing=true)     | GPU (CUDA) | FP16      |  34.85  |  50.23   |   38.72   |  1212   |    3.619    |
| `traffic2_30fps` | YOLOv8s (.engine, realtime_pacing=true)     | GPU (CUDA) | FP16      |  27.92  |  38.10   |   40.01   |  1187   |    4.31     |
| `traffic2_30fps` | YOLOv8n                                     | CPU        | FP32      |  12.18  |  30.00   |   46.80   |   700   |    51.44    |
| `traffic2_30fps` | YOLOv8n                                     | CPU        | INT8      |  10.08  |  30.00   |   47.18   |   801   |    52.19    |
| `traffic2_30fps` | YOLOv8s                                     | CPU        | FP32      |  6.20   |  30.00   |   45.58   |   987   |    55.15    |
| `2cats_30fps`    | YOLOv8n (single threaded)                   | GPU (CUDA) | FP16      |  30.77  |  47.72   |   3.83    |   19    |    30.73    |
| `2cats_30fps`    | YOLOv8n (single threaded)                   | GPU (CUDA) | FP32      |  30.55  |  44.16   |   4.27    |   15    |    30.92    |
| `2cats_30fps`    | YOLOv8s (single threaded)                   | GPU (CUDA) | FP32      |  30.11  |  36.07   |   9.67    |   15    |    31.04    |
| `2cats_30fps`    | YOLOv8n (.engine, realtime_pacing=true)     | GPU (CUDA) | FP16      |  38.36  |  54.85   |   40.03   |   818   |    4.585    |
| `2cats_30fps`    | YOLOv8s (.engine, realtime_pacing=true)     | GPU (CUDA) | FP16      |  30.83  |  39.24   |   36.86   |   849   |    3.24     |
| `2cats_30fps`    | YOLOv8n                                     | CPU        | FP32      |  12.24  |  30.00   |   45.53   |   482   |    38.00    |
| `2cats_30fps`    | YOLOv8n                                     | CPU        | INT8      |  10.31  |  30.00   |   45.42   |   550   |    38.55    |
| `2cats_30fps`    | YOLOv8s                                     | CPU        | FP32      |  6.09   |  30.00   |   44.05   |   695   |    41.86    |
