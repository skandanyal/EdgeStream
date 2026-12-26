# EdgeStream

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=for-the-badge&logo=c%2B%2B&logoColor=white)](https://en.cppreference.com/w/cpp/20)
[![NVIDIA TensorRT](https://img.shields.io/badge/NVIDIA%20TensorRT-11.0-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-13.3-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.31-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![SQLite3](https://img.shields.io/badge/SQLite-3-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://sqlite.org/)
[![CMake](https://img.shields.io/badge/CMake-3.20+-064F8C?style=for-the-badge&logo=cmake&logoColor=white)](https://cmake.org/)
[![GoogleTest](https://img.shields.io/badge/GoogleTest-29%20Passed-success?style=for-the-badge&logo=google&logoColor=white)](https://github.com/google/googletest)
[![Linux](https://img.shields.io/badge/Linux-Ubuntu-FCC624?style=for-the-badge&logo=linux&logoColor=black)](https://ubuntu.com/)

**EdgeStream** is an asynchronous, high-throughput edge video analytics engine implemented in modern **C++20**. Engineered for memory-constrained edge hardware, it decouples camera-rate I/O ingestion from accelerated tensor inference (**YOLOv8** & NMS-free **RT-DETR-l**), **ByteTrack + 8-state Kalman Filter** multi-object tracking, and stream-time polygon zone compliance monitoring.

Inference is accelerated via a 3-tier fallback execution engine: **Native TensorRT 11 C++ Plans (`.engine`)** $\rightarrow$ **ONNX Runtime on NVIDIA GPU (CUDA EP)** $\rightarrow$ **ONNX on CPU (OpenCV DNN / ORT CPU)**.

All pipeline telemetry—throughput, queue occupancy, frame drops, and thread exit latencies—is offloaded to a dedicated **async SQLite3 WAL writer thread** with prepared statements and batched transactions.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Ingestion ["Ingestion Subsystem (CPU Worker)"]
        A["Video Stream (RTSP / USB / MP4)"] --> B["H.264 / Codec Decoder"]
        B --> C["Producer Thread"]
    end

    C -->|"Atomic Overwrite\nDrop-Oldest on Full"| D[("Bounded RingBuffer<FramePacket>\nPre-allocated Memory + Stream PTS")]

    subgraph Analytics ["Analytics Subsystem (Consumer / GPU Worker)"]
        D --> E{"3-Tier Fallback Inference Engine\n(YOLOv8 & RT-DETR-l)"}
        E -->|"Stage 1: Primary"| E1["NVIDIA TensorRT 11 C++\nNative .engine (Tensor Cores)"]
        E -->|"Stage 2: GPU Fallback"| E2["ONNX Runtime C++\nCUDA Execution Provider"]
        E -->|"Stage 3: CPU Fallback"| E3["OpenCV DNN / ORT CPU\nSoftware Fallback"]
        
        E1 --> F["Architecture-Aware Post-Processing\n(YOLO NMS / RT-DETR NMS-Free)"]
        E2 --> F
        E3 --> F

        F --> G["ByteTracker + 8-State Kalman Filter\n(2-Stage High/Low Assoc & Coasting)"]
        G --> H["Stream-Time Zone Compliance\n(Dual-Anchor Footpoint + Centroid)"]
        H --> I["Display / Telemetry Output\n(HUD Rendering or Headless Log)"]
    end

    Analytics -->|"Non-Blocking Queue"| J[("Async SQLite3 WAL Writer Thread\n(Prepared Stmts + Batched Commits)")]
```

---

## Deep Dive: Core Engineering Mechanics

### 1. The Shock Absorber: Lossy Bounded Ring Buffer

When ingesting live hardware feeds, the physical camera clock (33.3 ms/frame) will not pause for downstream compute. Standard queues either exhaust system memory (unbounded) or stall the video source (blocking). EdgeStream implements an atomic **drop-oldest eviction policy**:

```mermaid
flowchart LR
    A["Incoming Frame"] --> B{"Buffer Full?\n(count == capacity)"}
    B -- Yes --> C["Advance Head Pointer\n(head = (head + 1) % cap)"]
    C --> D["Increment Dropped Counter\n(atomic uint64_t)"]
    D --> E["Overwrite Oldest Slot\nstd::move(frame)"]
    B -- No --> E
    E --> F["Notify Consumer via CV"]
```

- **Memory Guarantee:** Contiguous vector storage pre-allocated once in the constructor. Zero dynamic allocations in the hot ingestion loop.
- **Freshness Guarantee:** The consumer never processes stale buffered video; it always evaluates live reality.

---

### 2. Multi-Backend Inference Pipeline with Graceful Fallback

EdgeStream implements a robust 3-stage fallback sequence to guarantee continuous execution across heterogeneous hardware:

1. **Stage 1 (TensorRT Native `.engine`)**: Reads serialized plans compiled for the specific GPU architecture, binds GPU device addresses via `context->setInputTensorAddress()` / `setOutputTensorAddress()`, executes asynchronously via `context->enqueueV3(stream)`, and streams tensors via `cudaMemcpyAsync`.
2. **Stage 2 (ONNX Runtime CUDA EP)**: If the `.engine` plan is absent or incompatible, EdgeStream automatically falls back to ONNX Runtime with the NVIDIA CUDA Execution Provider, supporting both FP32 and half-precision FP16 tensors dynamically.
3. **Stage 3 (ONNX on CPU)**: If CUDA is unavailable, inference routes seamlessly through CPU execution (OpenCV DNN or ONNX Runtime CPU) without crashing.

---

### 3. Spatial-Temporal Zone Compliance & ByteTrack Motion Tracking

- **ByteTrack + 8-State Kalman Filter (`BYTETRACK`):** Predicts bounding-box trajectories (`[cx, cy, a, h, vx, vy, va, vh]`) and performs two-stage association—matching high-confidence detections (`>= 0.50`) first, then recovering occluded targets from low-confidence detections (`[0.10, 0.50)`) without spawning false-positive tracks. (Legacy greedy IoU `Tracker` remains selectable via `algorithm: "IOU"`.)
- **Stream-Time Dwell & Grace Window:** Loitering evaluation employs dual-anchor tests (footpoint + bounding box centroid) driven by **monotonic video stream timestamps** (`FramePacket::stream_time_sec`) rather than wall-clock compute time, paired with a **0.75-second temporal grace window** (`grace_period_seconds: 0.75`) so loitering alerts stay accurate in both real-time paced and `--uncapped` offline runs.

---

## Hardware Profiling Platform

All empirical benchmarks were recorded on the following physical edge workstation:

- **Processor (CPU):** AMD Ryzen 5 6600H (6 Cores / 12 Threads @ 3.3 GHz base, 4.5 GHz boost)
- **System Memory:** 8 GB DDR5 RAM
- **Graphics (GPU):** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB GDDR6 VRAM, Ampere Architecture, Compute Capability `sm_86`)
- **Operating System:** Linux (Ubuntu LTS, Kernel 7.0.0-42-generic)
- **Acceleration Stack:** CUDA 13.3 + TensorRT 11.0 + CuDNN 9.0 + ONNX Runtime 1.31
- **Operating Conditions:** AC Power connected (charging), OS set to **Performance Mode**.
- **Video Workloads:** Full HD (1920×1080) @ 30.0 FPS. RingBuffer capacity bounded to **50 frames**.

---

## Empirical Benchmarks & Telemetry

Empirical metrics captured directly by the embedded SQLite telemetry recorder across controlled runs on Full HD (1080p @ 30 FPS) streams:

### 1. Dense Multi-Target Workload (`traffic2_30fps.mp4` — Full HD 1080p @ 30 FPS)

| Architecture / Setup                 | Backend        | Precision | Throughput (Avg) | Throughput (Peak) | Avg Queue Depth | Dropped Frames | Elapsed Time |
|:-------------------------------------|:---------------|:----------|:----------------:|:-----------------:|:---------------:|:--------------:|:------------:|
| **YOLOv8n + ByteTrack (uncapped)**   | **TensorRT**   | **FP16**  |  **79.40 FPS**   |  **120.00 FPS**   |   46.30 / 50    |      980       |  **4.43 s**  |
| **YOLOv8s + ByteTrack (uncapped)**   | **TensorRT**   | **FP16**  |  **53.93 FPS**   |   **75.13 FPS**   |   43.39 / 50    |     1,132      |  **3.67 s**  |
| **RT-DETR-l + ByteTrack (uncapped)** | **TensorRT**   | **FP16**  |  **26.94 FPS**   |   **38.58 FPS**   |   39.10 / 50    |     1,208      |  **4.60 s**  |
| **YOLOv8n + ByteTrack (paced)**      | **TensorRT**   | **FP16**  |  **28.44 FPS**   |  **120.00 FPS**   |  **0.02 / 50**  |     **0**      |   47.20 s    |
| **YOLOv8s + ByteTrack (paced)**      | **TensorRT**   | **FP16**  |  **28.56 FPS**   |   **76.15 FPS**   |  **0.10 / 50**  |     **0**      |   46.94 s    |
| **RT-DETR-l + ByteTrack (paced)**    | **TensorRT**   | **FP16**  |  **28.44 FPS**   |   **43.69 FPS**   |  **0.08 / 50**  |     **0**      |   46.65 s    |
| **YOLOv8n + ByteTrack (paced)**      | **GPU (CUDA)** | **FP16**  |  **29.70 FPS**   |  **117.12 FPS**   |  **0.24 / 50**  |     **0**      |   46.42 s    |
| **YOLOv8s + ByteTrack (paced)**      | **GPU (CUDA)** | **FP32**  |  **28.85 FPS**   |   **61.37 FPS**   |  **0.23 / 50**  |     **0**      |   46.48 s    |
| **RT-DETR-l + ByteTrack (paced)**    | **GPU (CUDA)** | **FP32**  |  **16.80 FPS**   |     30.00 FPS     | **48.35 / 50**  |      554       |   45.95 s    |
| **YOLOv8n + ByteTrack (paced)**      | **CPU**        | **FP32**  |  **15.81 FPS**   |     30.00 FPS     | **46.36 / 50**  |      506       |   51.97 s    |
| **YOLOv8n + ByteTrack (paced)**      | **CPU**        | **INT8**  |  **13.03 FPS**   |     30.00 FPS     | **46.42 / 50**  |      658       |   51.41 s    |
| **YOLOv8s + ByteTrack (paced)**      | **CPU**        | **FP32**  |   **6.64 FPS**   |     30.00 FPS     | **45.53 / 50**  |      964       |   54.97 s    |

---

### 2. Sparse Multi-Target Workload (`2cats_30fps.mp4` — Full HD 1080p @ 30 FPS)

| Architecture / Setup                 | Backend        | Precision | Throughput (Avg) | Throughput (Peak) | Avg Queue Depth | Dropped Frames | Elapsed Time |
|:-------------------------------------|:---------------|:----------|:----------------:|:-----------------:|:---------------:|:--------------:|:------------:|
| **YOLOv8n + ByteTrack (uncapped)**   | **TensorRT**   | **FP16**  |  **97.42 FPS**   | **120.00 FPS** 🚀 |   34.82 / 50    |      862       |  **0.84 s**  |
| **YOLOv8s + ByteTrack (uncapped)**   | **TensorRT**   | **FP16**  |  **57.88 FPS**   |   **77.77 FPS**   |   42.71 / 50    |      771       |  **3.09 s**  |
| **RT-DETR-l + ByteTrack (uncapped)** | **TensorRT**   | **FP16**  |  **24.43 FPS**   |   **32.78 FPS**   |   35.83 / 50    |      856       |  **4.02 s**  |
| **YOLOv8n + ByteTrack (paced)**      | **TensorRT**   | **FP16**  |  **28.48 FPS**   |  **120.00 FPS**   |  **0.03 / 50**  |     **0**      |   33.74 s    |
| **YOLOv8s + ByteTrack (paced)**      | **TensorRT**   | **FP16**  |  **28.70 FPS**   |   **76.39 FPS**   |  **0.14 / 50**  |     **0**      |   33.50 s    |
| **RT-DETR-l + ByteTrack (paced)**    | **TensorRT**   | **FP16**  |  **28.54 FPS**   |   **32.48 FPS**   |  **0.51 / 50**  |     **0**      |   33.11 s    |
| **YOLOv8n + ByteTrack (paced)**      | **GPU (CUDA)** | **FP16**  |  **30.20 FPS**   |  **116.28 FPS**   |  **0.34 / 50**  |     **0**      |   33.08 s    |
| **YOLOv8s + ByteTrack (paced)**      | **GPU (CUDA)** | **FP32**  |  **29.00 FPS**   |   **62.58 FPS**   |  **0.32 / 50**  |     **0**      |   33.18 s    |
| **RT-DETR-l + ByteTrack (paced)**    | **GPU (CUDA)** | **FP32**  |  **13.64 FPS**   |     30.00 FPS     | **47.18 / 50**  |      494       |   33.09 s    |
| **YOLOv8n + ByteTrack (paced)**      | **CPU**        | **FP32**  |  **16.09 FPS**   |     30.00 FPS     | **44.96 / 50**  |      342       |   37.63 s    |
| **YOLOv8n + ByteTrack (paced)**      | **CPU**        | **INT8**  |  **13.06 FPS**   |     30.00 FPS     | **46.28 / 50**  |      444       |   38.23 s    |
| **YOLOv8s + ByteTrack (paced)**      | **CPU**        | **FP32**  |   **6.83 FPS**   |     30.00 FPS     | **44.14 / 50**  |      668       |   41.16 s    |

---

### Key Empirical Findings

1. **Async SQLite Telemetry Unlocked $1.9\times$ to $2.5\times$ Higher GPU Throughput:**
   - Moving SQLite inserts off the consumer loop onto a dedicated WAL writer thread with prepared statements and 30-frame batches jumped uncapped **YOLOv8n TensorRT FP16** from **34.85 → 79.40 FPS** (`traffic2`) and **38.36 → 97.42 FPS** (`2cats`), and **YOLOv8s** from **27.92 → 53.93 FPS** (`traffic2`) and **30.83 → 57.88 FPS** (`2cats`).
2. **Zero-Drop Paced GPU Streams:**
   - In `--paced` mode, all **TensorRT FP16** and **ONNX CUDA** YOLOv8 runs (plus **RT-DETR-l TensorRT FP16**) achieved **`0` dropped frames** with average queue depths between **0.02 and 0.51 frames**.
3. **TensorRT FP16 Makes `RT-DETR-l` Real-Time:**
   - ONNX CUDA FP32 runs `rtdetr-l` at **13.6–16.8 FPS** (`494–554` drops), whereas compiling to TensorRT FP16 achieves **28.4–28.5 FPS** paced with **`0` dropped frames** and up to **38.6–43.7 FPS** peak.
4. **ByteTrack + Kalman Filter Overhead is Negligible:**
   - On `traffic2_30fps.mp4` (`YOLOv8n` TensorRT FP16 uncapped), **ByteTrack** (`79.40 FPS`) matched legacy **IOU** (`78.07 FPS`) with identical `0`-drop, `0.02–0.03` queue depth in paced mode.

---

## Proof of Concept & Visual Demonstrations

Both demonstrations below showcase execution captures of the pipeline running the higher-fidelity **YOLOv8s** (11.2M parameters) model accelerated on **NVIDIA GPU** at real-time 30 FPS:

### Scenario A: Sparse Target & Polygon Loitering Alert
_Demonstrates persistent track ID retention and spatial-temporal dwell monitoring. Once a target loiters inside the designated polygon for longer than the **3.0-second minimum dwell threshold**, the bounding box and geofence dynamically turn **RED**._

![Sparse Tracking Demo](assets/cats_recording.gif)

### Scenario B: Dense Multi-Vehicle Tracking & Ingestion Drain
_Demonstrates multi-object track persistence and greedy IoU data association across 20–36 concurrent vehicles in dense traffic. Under real-time GPU inference, the consumer worker drains the ring buffer with zero stalls and minimal frame loss._

![Dense Traffic Demo](assets/traffic_recording.gif)

---

## System Configuration (`config.yaml`)

EdgeStream decouples operational tuning from compilation. All runtime parameters are controlled via `config.yaml` without requiring a rebuild:

### 1. Model & Inference Architecture (`model`)
- **`path`** *(string)*: Relative or absolute path to the neural network weights or plan. Supports:
  - **Native TensorRT Plans (`.engine`)**: e.g., `models/yolov8n_fp16.engine`, `models/yolov8s_fp16.engine`, `models/rtdetr-l_fp16.engine`.
  - **ONNX Models (`.onnx`)**: e.g., `models/yolov8n.onnx`, `models/yolov8s.onnx`, `models/rtdetr-l.onnx`, `models/yolov8n_int8.onnx`.
- **`architecture`** *(string)*: Model output tensor layout & postprocessing mode:
  - `"AUTO"`: **(Recommended)** Automatically detects YOLOv8 vs. RT-DETR from the model filename or output tensor shape.
  - `"YOLO"`: YOLOv8 `[1, 84, 8400]` output with `NMSBoxes` filtering.
  - `"RTDETR"`: RT-DETR `[1, 300, 84]` normalized query output (NMS-free).
- **`onnx_path`** *(string, optional)*: Explicit fallback ONNX path used if the primary `.engine` plan is missing or incompatible. If omitted, EdgeStream automatically deduces the matching ONNX model from the same directory.
- **`backend`** *(string)*: Execution tier preference:
  - `"AUTO"`: **(Recommended)** Executes the strict 3-tier fallback sequence: `.engine` (TensorRT) $\rightarrow$ ONNX on GPU (CUDA EP) $\rightarrow$ ONNX on CPU.
  - `"ENGINE"`: Prioritizes native TensorRT `.engine` execution on GPU Tensor Cores (falls back to ONNX GPU/CPU if engine fails).
  - `"CUDA"`: Forces ONNX Runtime with NVIDIA CUDA Execution Provider (falls back to CPU if CUDA fails).
  - `"CPU"`: Bypasses GPU entirely and runs via CPU (OpenCV DNN / ONNX Runtime CPU).

### 2. Ingestion Buffer Governance (`buffer_configs`)
- **`capacity`** *(integer)*: Maximum number of pre-allocated frame slots in the lossy circular ring buffer (default: `50`). Protects system RAM against memory exhaustion when producer ingestion outpaces consumer processing.
- **`num_producers`** *(integer)*: Number of producer threads (clamped to `1` in single-source mode to prevent consumer deadlock).

### 3. Image Dimensions (`image_configs`)
- **`image_width`** *(integer)*: Input tensor width expected by the model architecture (default: `640`).
- **`image_height`** *(integer)*: Input tensor height expected by the model architecture (default: `640`).

### 4. Detection & Execution Pipeline (`pipeline_configs`)
- **`score_threshold`** *(float)*: Minimum confidence threshold for class filtering (default: `0.30`; automatically lowered to `tracker_configs.low_thresh` in `"BYTETRACK"` mode so Stage-2 receives low-confidence detections).
- **`nms_threshold`** *(float)*: Intersection-over-Union (IoU) overlap threshold used during Non-Maximum Suppression in YOLO mode (default: `0.45`).
- **`confidence_threshold`** *(float)*: Initial confidence filter applied prior to NMS / postprocessing (default: `0.30`; lowered to `low_thresh` in `"BYTETRACK"` mode).
- **`realtime_pacing`** *(boolean)*:
  - `true`: Paces the producer thread to match the video stream's native frame rate (~33.3 ms/frame for 30 FPS), accurately simulating a live RTSP or USB camera feed.
  - `false`: Disables producer sleep, feeding frames at maximum CPU decoding speed to benchmark raw GPU compute throughput and saturation limits.
- **`headless`** *(boolean)*:
  - `false`: Launches a scaled 1280×720 HighGUI window rendering bounding boxes, track IDs, dwell times, and HUD metrics.
  - `true`: Disables window rendering entirely, logging metrics to stdout for headless edge servers or CLI benchmarking.

### 5. Multi-Object Tracking & Kalman Filter (`tracker_configs`)
- **`algorithm`** *(string)*: `"BYTETRACK"` (default; two-stage association + 8-state Kalman filter) or `"IOU"` (legacy greedy IoU tracker).
- **`high_thresh`** *(float)*: Stage-1 high-confidence threshold (`0.50`). Detections above this can match tracks or spawn new IDs.
- **`low_thresh`** *(float)*: Stage-2 low-confidence floor (`0.10`). Detections in `[low_thresh, high_thresh)` recover occluded tracks without spawning false positives.
- **`match_thresh`** *(float)*: Minimum IoU overlap to match detections to predicted tracks (`0.30`; also mapped to `iou_threshold` in `"IOU"` mode).
- **`track_buffer`** *(integer)*: Maximum consecutive lost frames before purging a track (`30`; mapped to `max_lost_frames` in `"IOU"` mode).
- **`max_coast_frames`** *(integer)*: Maximum lost frames to output the Kalman-predicted coasting box (`3`).
- **`min_box_area`** *(float)*: Minimum bounding box area in $\text{px}^2$ to filter tiny noise (`10.0`).
- **`kalman_position_weight`** / **`kalman_velocity_weight`** *(float)*: Process/measurement noise scaling weights (`0.05` / `0.00625`).

### 6. Zone Geofencing & Compliance (`zone_configs`)
- **`min_dwell_time_seconds`** *(float)*: Loitering threshold in seconds required for a tracked object inside the polygon to escalate from safe presence to a violation alert (turns box and boundary **RED**; default: `3.0`).
- **`grace_period_seconds`** *(float)*: Temporal grace window in seconds (default: `0.75`). Prevents accumulated dwell time from resetting to zero during momentary occlusions or transient detection flickers.
- **`polygon`** *(list of [x, y])*: Ordered list of 2D vertex coordinates in pixel space defining an arbitrary convex or concave geofenced boundary.

### 7. Relational Telemetry Storage (`database`)
- **`path`** *(string)*: Destination file path for the ephemeral SQLite3 operational telemetry database (default: `database/EdgeStream_data.db`). Managed by the async WAL writer thread and reset on process teardown.

---

## Verification & Systems Safety

The automated test suite ([tests/tests.cpp](file:///home/skandan-c-y/CLionProjects/EdgeStream/tests/tests.cpp)) covers the core failure modes of edge pipelines across **29 comprehensive test cases in 8 test suites**:

```text
[==========] Running 29 tests from 8 test suites.
[  PASSED  ] 29 tests.
```

### Coverage Highlights:

1. **Multi-Backend & Multi-Architecture Inference (`DetectorTest` — 5 tests):**
   - `ONNX_CPU_ExecutionAndDetection`, `ONNX_GPU_ExecutionAndDetection`, `TensorRT_Engine_GPU_ExecutionAndDetection`, `AutomaticFallbackSequenceFromMissingEngineToONNX`, and `RTDETR_L_ExecutionAndDetection` (NMS-free RT-DETR-l verification).
2. **Concurrency Safety & Deadlock Prevention (`RingBufferConcurrencyTest` — 2 tests):** Multi-threaded stress tests push 1,000 frames concurrently across multiple producers to assert zero race conditions.
3. **Buffer Overrun & Memory Protection (`RingBufferTest` — 4 tests):** Verifies drop-oldest eviction, dropped frame counters, and strict FIFO ordering.
4. **Kalman Filter & ByteTrack (`KalmanFilterTest` — 2 tests, `ByteTrackerTest` — 3 tests):** Validates 8-state constant-velocity prediction, degenerate dimension clamping, Stage-2 low-confidence occlusion recovery, noise rejection, coasting, and `track_buffer` purging.
5. **Legacy Tracker (`TrackerTest` — 4 tests):** Asserts sticky track IDs, occlusion coasting, custom `TrackerConfig` wiring, and `reset()`.
6. **Stream-Time Zone Compliance (`ZoneMonitorTest` — 4 tests):** Validates point-in-polygon math, explicit stream-timestamp dwell independent of wall clock, and grace-window retention/expiry.
7. **Async SQLite Telemetry (`DatabaseTest` — 5 tests):** Validates schema creation, async batch flushing (`> kBatchSize`), concurrent multi-thread logging, destructor flush guarantees, and aggregate SQL metrics.

---

## Build & Execution

### 1. Prerequisites

Install the required C++20 build tools and native dependencies (Ubuntu 22.04 / 24.04 LTS):

```bash
sudo apt-get update && sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    libopencv-dev \
    libsqlite3-dev \
    libyaml-cpp-dev
```

Ensure NVIDIA drivers and CUDA Toolkit are installed on your host system:

```bash
nvidia-smi
nvcc --version
```

---

### 2. Model Provisioning & TensorRT Engine Compilation

> [!IMPORTANT]
> **No Pre-Compiled Model Binaries Shipped:** EdgeStream does **not** ship with pre-compiled model binaries or neural network weights (neither `.pt`, `.onnx`, nor `.engine`). Users are expected to supply their own models regardless of format (`.pt`, `.onnx`, or custom fine-tuned weights).

To streamline model preparation, EdgeStream includes a dedicated compilation tool ([models/build_engine.py](file:///home/skandan-c-y/CLionProjects/EdgeStream/models/build_engine.py)) that automatically converts PyTorch (`.pt`) or ONNX models into hardware-optimized TensorRT `.engine` execution plans and places them directly into `models/`.

#### Option A: Interactive Wizard (Simplest)
Simply run the script with no arguments. It will prompt you for the model specs and compile the engine:
```bash
python3 models/build_engine.py
```
```text
[INFO] EdgeStream TensorRT Engine Builder
[PROMPT] Enter model name or path (e.g. yolov8n, yolov8s, path/to/model.pt or .onnx) [default: yolov8n]: yolov8n
[PROMPT] Target precision (fp16 / fp32) [default: fp16]: fp16
[PROMPT] Input image size (square dimension, e.g. 640) [default: 640]: 640
[PROMPT] Maximum GPU workspace memory in GB [default: 2]: 2
[PROMPT] Output directory [default: models/]: models/
[INFO] Target model: yolov8n
[INFO] Target precision: fp16
[INFO] Input resolution: 640x640
[INFO] Workspace memory limit: 2 GB
[INFO] Output directory: /home/skandan-c-y/CLionProjects/EdgeStream/models
[STAGE 1/2] Converting/verifying ONNX representation...
[STAGE 2/2] Compiling TensorRT execution plan (FP16)...
[SUCCESS] Engine successfully compiled and serialized: models/yolov8n_fp16.engine
```

#### Option B: Non-Interactive CLI Flags
You can also supply all model specifications directly via CLI flags:
```bash
# Build YOLOv8n FP16 engine from PyTorch weights
python3 models/build_engine.py --model yolov8n --precision fp16

# Build YOLOv8s FP16 engine with 4 GB workspace
python3 models/build_engine.py --model yolov8s --precision fp16 --workspace 4

# Compile an existing custom ONNX model directly
python3 models/build_engine.py --onnx models/my_detector.onnx --precision fp16 --imgsz 640

# Show all available flags
python3 models/build_engine.py --help
```

---

### 3. Build Instructions (C++ Pipeline)

Configure and compile EdgeStream using CMake:

```bash
# 1. Configure build with Release optimizations (-O3 -march=native)
cmake -B cmake-build-release -DCMAKE_BUILD_TYPE=Release

# 2. Build the primary pipeline application and automated test suite
cmake --build cmake-build-release --config Release -j$(nproc)
```

Compiled binaries will be generated in `cmake-build-release/`:
- `cmake-build-release/main`: Primary multi-threaded edge analytics engine.
- `cmake-build-release/run_tests`: Standalone GoogleTest verification suite.

---

### 4. Running the Pipeline

```bash
# Run with default settings from config.yaml
./cmake-build-release/main assets/traffic2_30fps.mp4

# Run in uncapped benchmark mode (full GPU saturation)
./cmake-build-release/main assets/traffic2_30fps.mp4 --uncapped

# Run in headless mode (no GUI window rendering overhead)
./cmake-build-release/main assets/traffic2_30fps.mp4 --headless --uncapped

# Run on live USB webcam
./cmake-build-release/main 0

# Run the automated verification test suite (29 tests)
./cmake-build-release/run_tests
```

---

## Repository Structure

```text
EdgeStream/
├── .github/workflows/
│   └── main.yml            # GitHub Actions CI ([run tests] / workflow_dispatch)
├── assets/                 # Video streams and benchmark assets
├── config.yaml             # Runtime pipeline configuration (models, ByteTrack, pacing, geofences)
├── database/               # Ephemeral SQLite3 operational telemetry storage
├── include/
│   ├── byteTracker.hpp     # Two-stage ByteTrack multi-object tracker interface
│   ├── database.hpp        # Async RAII SQLite3 WAL telemetry interface
│   ├── detector.hpp        # 3-tier fallback inference engine (YOLOv8 & RT-DETR-l)
│   ├── kalmanFilter.hpp    # 8-state bounding-box constant-velocity Kalman filter
│   ├── ringBuffer.hpp      # Zero-allocation, lossy runtime-dynamic circular buffer
│   ├── tracker.hpp         # Legacy greedy IoU tracker & TrackedObject definitions
│   └── zoneMonitor.hpp     # Stream-time polygon inclusion & loitering engine
├── models/
│   └── build_engine.py     # Interactive & CLI TensorRT engine builder (YOLO & RT-DETR-l)
├── src/
│   ├── byteTracker.cpp     # ByteTrack Stage-1/Stage-2 association & coasting
│   ├── database.cpp        # Background SQLite WAL writer thread & aggregate queries
│   ├── detector.cpp        # TensorRT 11 C++ execution, ONNX fallback, & postprocessing
│   ├── kalmanFilter.cpp    # Kalman predict/update with Joseph-form covariance
│   ├── tracker.cpp         # Legacy greedy IoU tracker implementation
│   └── zoneMonitor.cpp     # Point-in-polygon math & stream-time alert rendering
├── tests/
│   └── tests.cpp           # GoogleTest suite (29 tests across 8 suites)
├── AGENTS.md               # AI coding agent guidance & invariants
├── CMakeLists.txt          # Unified build script with dynamic RPATH & CUDA/TRT guards
├── Dockerfile              # Multi-stage portable Ubuntu 24.04 build & runtime image
└── main.cpp                # Decoupled Producer-Consumer pipeline entry point
```
