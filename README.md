# EdgeStream

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=for-the-badge&logo=c%2B%2B&logoColor=white)](https://en.cppreference.com/w/cpp/20)
[![NVIDIA TensorRT](https://img.shields.io/badge/NVIDIA%20TensorRT-11.0-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-13.3-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.31-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![SQLite3](https://img.shields.io/badge/SQLite-3-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://sqlite.org/)
[![CMake](https://img.shields.io/badge/CMake-3.20+-064F8C?style=for-the-badge&logo=cmake&logoColor=white)](https://cmake.org/)
[![GoogleTest](https://img.shields.io/badge/GoogleTest-16%20Passed-success?style=for-the-badge&logo=google&logoColor=white)](https://github.com/google/googletest)
[![Linux](https://img.shields.io/badge/Linux-Ubuntu-FCC624?style=for-the-badge&logo=linux&logoColor=black)](https://ubuntu.com/)

**EdgeStream** is an asynchronous, high-throughput edge video analytics engine implemented in modern **C++20**. Engineered for memory-constrained edge hardware, it decouples camera-rate I/O ingestion from accelerated tensor inference, spatial-temporal multi-object tracking, and polygon zone compliance monitoring.

Inference is accelerated via a 3-tier fallback execution engine: **Native TensorRT 11 C++ Plans (`.engine`)** $\rightarrow$ **ONNX Runtime on NVIDIA GPU (CUDA EP)** $\rightarrow$ **ONNX on CPU (OpenCV DNN / ORT CPU)**.

All pipeline telemetry—throughput, queue occupancy, frame drops, and thread exit latencies—is logged dynamically at microsecond precision to an embedded SQLite3 database.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Ingestion ["Ingestion Subsystem (CPU Worker)"]
        A["Video Stream (RTSP / USB / MP4)"] --> B["H.264 / Codec Decoder"]
        B --> C["Producer Thread"]
    end

    C -->|"Atomic Overwrite\nDrop-Oldest on Full"| D[("Bounded RingBuffer<cv::Mat>\nPre-allocated Memory")]

    subgraph Analytics ["Analytics Subsystem (Consumer / GPU Worker)"]
        D --> E{"3-Tier Fallback Inference Engine"}
        E -->|"Stage 1: Primary"| E1["NVIDIA TensorRT 11 C++\nNative .engine (Tensor Cores)"]
        E -->|"Stage 2: GPU Fallback"| E2["ONNX Runtime C++\nCUDA Execution Provider"]
        E -->|"Stage 3: CPU Fallback"| E3["OpenCV DNN / ORT CPU\nSoftware Fallback"]
        
        E1 --> F["Vectorized Tensor Post-Processing"]
        E2 --> F
        E3 --> F

        F --> G["Greedy IoU Multi-Object Tracker\n(3-Frame Occlusion Coasting)"]
        G --> H["Polygon Zone Compliance Engine\n(Dual-Anchor Footpoint + Centroid)"]
        H --> I["Display / Telemetry Output\n(HUD Rendering or Headless Log)"]
    end

    Analytics -->|"Microsecond Telemetry"| J[("Embedded SQLite3 Database")]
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

### 3. Spatial-Temporal Zone Compliance & Track Coasting

- **Dual-Anchor Tracking:** Targets are tracked using greedy IoU data association augmented with a **3-frame coasting window** (`max_coast_frames: 3`) to preserve track continuity through momentary occlusions.
- **Dwell Time Grace Window:** Loitering evaluation employs dual-anchor tests (footpoint + bounding box centroid) with a **0.75-second temporal grace window** (`grace_period_seconds: 0.75`). Transient frame drops or detection flickers do not reset active loitering accumulation.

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

| Architecture / Setup            | Backend        | Precision | Throughput (Avg) | Throughput (Peak) | Avg Queue Depth | Dropped Frames | Elapsed Time | Execution Profile                                                                                                    |
|:--------------------------------|:---------------|:----------|:----------------:|:-----------------:|:---------------:|:--------------:|:------------:|:---------------------------------------------------------------------------------------------------------------------|
| **YOLOv8n (.engine, uncapped)** | **TensorRT**   | **FP16**  |  **34.85 FPS**   |   **50.23 FPS**   |   38.72 / 50    |     1,212      |  **3.62 s**  | **Full Saturation:** Producer decoded at ~180 FPS; GPU consumed at up to 50.2 FPS. Ingestion completed in 3.6s.      |
| **YOLOv8s (.engine, uncapped)** | **TensorRT**   | **FP16**  |  **27.92 FPS**   |   **38.10 FPS**   |   40.01 / 50    |     1,187      |  **4.31 s**  | **High-Capacity Engine:** 11.2M parameter model running at up to 38.1 FPS on Tensor Cores with zero host stalls.     |
| **YOLOv8n (paced)**             | **GPU (CUDA)** | **FP16**  |  **30.23 FPS**   |   **44.38 FPS**   |  **3.13 / 50**  |     **12**     |   44.16 s    | **Optimal Real-Time Stream:** Paced at 30 FPS; Tensor Cores drain queue down to 3.1 frames; 12 dropped frames total. |
| **YOLOv8n (paced)**             | **GPU (CUDA)** | **FP32**  |  **30.08 FPS**   |   **41.77 FPS**   |  **3.69 / 50**  |       34       |   43.42 s    | **Locked Real-Time:** Inference easily outpaces arrival; queue drained to ~3.7 frames.                               |
| **YOLOv8s (paced)**             | **GPU (CUDA)** | **FP32**  |  **29.48 FPS**   |   **33.77 FPS**   | **14.58 / 50**  |       16       |   44.46 s    | **Production Balance:** Real-time 29.5 FPS on dense traffic with 3.5× deeper model representation.                   |
| **YOLOv8n**                     | **CPU**        | **FP32**  |  **12.18 FPS**   |     30.00 FPS     | **46.80 / 50**  |      700       |   51.44 s    | **CPU Ingestion Lag:** Compute cannot match camera clock; buffer sheds 700 stale frames to stay current.             |
| **YOLOv8n**                     | **CPU**        | **INT8**  |  **10.08 FPS**   |     30.00 FPS     | **47.18 / 50**  |      801       |   52.19 s    | **Quantized Memory Footprint:** 3.5 MB binary; software CPU dequantization yields ~10.1 FPS.                         |
| **YOLOv8s**                     | **CPU**        | **FP32**  |   **6.20 FPS**   |     30.00 FPS     | **45.58 / 50**  |      987       |   55.15 s    | **Severe CPU Bottleneck:** CPU inference takes ~160 ms/frame; ring buffer continuously drops frames to avoid OOM.    |

---

### 2. Sparse Multi-Target Workload (`2cats_30fps.mp4` — Full HD 1080p @ 30 FPS)

| Architecture / Setup            | Backend        | Precision | Throughput (Avg) | Throughput (Peak) | Avg Queue Depth | Dropped Frames | Elapsed Time | Execution Profile                                                                                   |
|:--------------------------------|:---------------|:----------|:----------------:|:-----------------:|:---------------:|:--------------:|:------------:|:----------------------------------------------------------------------------------------------------|
| **YOLOv8n (.engine, uncapped)** | **TensorRT**   | **FP16**  |  **38.36 FPS**   | **54.85 FPS** 🚀  |   40.03 / 50    |      818       |  **4.58 s**  | **Peak Throughput Record:** Sustained 38.4 FPS, peaking at **54.85 FPS** on TensorRT 11 C++ engine. |
| **YOLOv8s (.engine, uncapped)** | **TensorRT**   | **FP16**  |  **30.83 FPS**   |   **39.24 FPS**   |   36.86 / 50    |      849       |  **3.24 s**  | **High-Fidelity Uncapped:** Full 1080p stream processed in 3.24 seconds with persistent tracking.   |
| **YOLOv8n (paced)**             | **GPU (CUDA)** | **FP16**  |  **30.77 FPS**   |   **47.72 FPS**   |  **3.83 / 50**  |       19       |   30.73 s    | **Low-Latency Edge:** Queue drained down to ~3.8 frames with 19 dropped frames over 900 frames.     |
| **YOLOv8n (paced)**             | **GPU (CUDA)** | **FP32**  |  **30.55 FPS**   |   **44.16 FPS**   |  **4.27 / 50**  |     **15**     |   30.92 s    | **Stable Baseline:** Clean queue drainage down to ~4 frames.                                        |
| **YOLOv8s (paced)**             | **GPU (CUDA)** | **FP32**  |  **30.11 FPS**   |   **36.07 FPS**   |  **9.67 / 50**  |     **15**     |   31.04 s    | **Real-Time Edge Standard:** Rock-solid 30.11 FPS delivery on higher-capacity model.                |
| **YOLOv8n**                     | **CPU**        | **FP32**  |  **12.24 FPS**   |     30.00 FPS     | **45.53 / 50**  |      482       |   38.00 s    | **CPU Ingestion Lag:** Buffer saturates at 91% capacity; drops 482 frames.                          |
| **YOLOv8n**                     | **CPU**        | **INT8**  |  **10.31 FPS**   |     30.00 FPS     | **45.42 / 50**  |      550       |   38.55 s    | **Quantized CPU Baseline:** Sustains ~10.3 FPS with 73% smaller disk footprint.                     |
| **YOLOv8s**                     | **CPU**        | **FP32**  |   **6.09 FPS**   |     30.00 FPS     | **44.05 / 50**  |      695       |   41.86 s    | **Severe CPU Bottleneck:** Drops 695 frames to avoid host crash.                                    |

---

### Key Empirical Findings

1. **Hardware Acceleration Factor ($2.5\times$ to $5.0\times$ Gain):**
   - On **YOLOv8n**, hardware acceleration jumped throughput from **12.2 FPS $\rightarrow$ 38.4–54.9 FPS** on native TensorRT plans.
   - On **YOLOv8s**, throughput expanded from **6.1 FPS $\rightarrow$ 30.8–39.2 FPS**, converting an unusable 6 FPS slide show into smooth real-time analytics.
2. **Paced vs. Uncapped Ingestion Dynamics:**
   - Under **Real-Time Pacing (`realtime_pacing: true`)**, the producer streams at 33.3 ms/frame (matching physical camera ingestion). The GPU drains the buffer to an average of **3.1–3.8 frames**, proving that the consumer is never the bottleneck.
   - Under **Uncapped Benchmarking (`realtime_pacing: false`)**, the CPU decoder floods the buffer at ~180 FPS. EdgeStream's drop-oldest mechanism protects the host from OOM while driving the TensorRT engine to its saturation limit (peaking at **54.85 FPS**).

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
  - **Native TensorRT Plans (`.engine`)**: e.g., `models/yolov8n_f16.engine`, `models/yolov8s_fp16.engine`.
  - **ONNX Models (`.onnx`)**: e.g., `models/yolov8n.onnx`, `models/yolov8s.onnx`, `models/yolov8n_int8.onnx`.
- **`onnx_path`** *(string, optional)*: Explicit fallback ONNX path used if the primary `.engine` plan is missing or incompatible. If omitted, EdgeStream automatically deduces the matching ONNX model from the same directory.
- **`backend`** *(string)*: Execution tier preference:
  - `"AUTO"`: **(Recommended)** Executes the strict 3-tier fallback sequence: `.engine` (TensorRT) $\rightarrow$ ONNX on GPU (CUDA EP) $\rightarrow$ ONNX on CPU.
  - `"ENGINE"`: Prioritizes native TensorRT `.engine` execution on GPU Tensor Cores (falls back to ONNX GPU/CPU if engine fails).
  - `"CUDA"`: Forces ONNX Runtime with NVIDIA CUDA Execution Provider (falls back to CPU if CUDA fails).
  - `"CPU"`: Bypasses GPU entirely and runs via CPU (OpenCV DNN / ONNX Runtime CPU).

### 2. Ingestion Buffer Governance (`buffer_configs`)
- **`capacity`** *(integer)*: Maximum number of pre-allocated frame slots in the lossy circular ring buffer (default: `50`). Protects system RAM against memory exhaustion when producer ingestion outpaces consumer processing.
- **`num_producers`** *(integer)*: Number of concurrent producer threads feeding the buffer (default: `1`).

### 3. Image Dimensions (`image_configs`)
- **`image_width`** *(integer)*: Input tensor width expected by the model architecture (default: `640`).
- **`image_height`** *(integer)*: Input tensor height expected by the model architecture (default: `640`).

### 4. Detection & Execution Pipeline (`pipeline_configs`)
- **`score_threshold`** *(float)*: Minimum confidence threshold required for class scores during bounding box filtering (default: `0.30`).
- **`nms_threshold`** *(float)*: Intersection-over-Union (IoU) overlap threshold used during Non-Maximum Suppression to eliminate duplicate bounding boxes (default: `0.45`).
- **`confidence_threshold`** *(float)*: Initial confidence filter applied to candidate anchor detections before NMS (default: `0.30`).
- **`realtime_pacing`** *(boolean)*:
  - `true`: Paces the producer thread to match the video stream's native frame rate (~33.3 ms/frame for 30 FPS), accurately simulating a live RTSP or USB camera feed.
  - `false`: Disables producer sleep, feeding frames at maximum CPU decoding speed to benchmark raw GPU compute throughput and saturation limits.
- **`headless`** *(boolean)*:
  - `false`: Launches a scaled 1280×720 HighGUI window rendering bounding boxes, track IDs, dwell times, and HUD metrics.
  - `true`: Disables window rendering entirely, logging metrics to stdout for headless edge servers or CLI benchmarking.

### 5. Zone Geofencing & Compliance (`zone_configs`)
- **`min_dwell_time_seconds`** *(float)*: Loitering threshold in seconds required for a tracked object inside the polygon to escalate from safe presence to a violation alert (turns box and boundary **RED**; default: `3.0`).
- **`grace_period_seconds`** *(float)*: Temporal grace window in seconds (default: `0.75`). Prevents accumulated dwell time from resetting to zero during momentary occlusions or transient detection flickers.
- **`polygon`** *(list of [x, y])*: Ordered list of 2D vertex coordinates in pixel space defining an arbitrary convex or concave geofenced boundary.

### 6. Relational Telemetry Storage (`database`)
- **`path`** *(string)*: Destination file path for the ephemeral SQLite3 operational telemetry database (default: `database/EdgeStream_data.db`). Reset on process teardown to prevent stale metric pollution.

---

## Verification & Systems Safety

The automated test suite ([tests/tests.cpp](file:///home/skandan-c-y/CLionProjects/EdgeStream/tests/tests.cpp)) covers the core failure modes of edge pipelines across **16 comprehensive test cases**:

```text
[==========] Running 16 tests from 6 test suites ran. (3836 ms total)
[  PASSED  ] 16 tests.
```

### Coverage Highlights:

1. **Multi-Backend Inference Verification (`DetectorTest`):**
   - `ONNX_CPU_ExecutionAndDetection`: Tests OpenCV DNN / ORT CPU execution and tensor extraction.
   - `ONNX_GPU_ExecutionAndDetection`: Tests NVIDIA CUDA Execution Provider and device memory transfers.
   - `TensorRT_Engine_GPU_ExecutionAndDetection`: Tests native TensorRT 11 C++ execution (`deserializeCudaEngine`, `enqueueV3`) on Tensor Cores.
   - `AutomaticFallbackSequenceFromMissingEngineToONNX`: Simulates missing engine files and verifies seamless fallback to ONNX GPU / CPU without crashing.
2. **Concurrency Safety & Deadlock Prevention (`RingBufferConcurrencyTest`):** Multi-threaded stress tests push 1,000 frames concurrently across multiple producers to assert zero race conditions.
3. **Buffer Overrun & Memory Protection (`RingBufferTest`):** Verifies that overflowing a full queue cleanly evicts the oldest elements, increments the dropped counter, and retains strict FIFO ordering.
4. **Temporal Identity Stability & Pruning (`TrackerTest`):** Asserts sticky track IDs across inter-frame displacement and validates 3-frame occlusion coasting.
5. **Spatial Compliance Mathematics (`ZoneMonitorTest`):** Validates point-in-polygon containment and ensures dwell-time clocks trigger alerts only when thresholds are breached.
6. **Telemetry Transactional Integrity (`DatabaseTest`):** Validates SQLite schema generation, multi-column metric logging, and aggregate mathematical queries.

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

# Run the automated verification test suite (16 tests)
./cmake-build-release/run_tests
```

---

## Repository Structure

```text
EdgeStream/
├── assets/                 # Video streams and benchmark assets
├── config.yaml             # Runtime pipeline configuration (backends, pacing, geofences)
├── database/               # Ephemeral SQLite3 operational telemetry storage
├── include/
│   ├── database.hpp        # RAII SQLite3 telemetry interface
│   ├── detector.hpp        # 3-tier fallback inference engine (TensorRT / ONNX CUDA / CPU)
│   ├── ringBuffer.hpp      # Zero-allocation, lossy runtime-dynamic circular buffer
│   ├── tracker.hpp         # Multi-object IoU data association interface with coasting
│   └── zoneMonitor.hpp     # Raycasting polygon inclusion & loitering engine
├── models/
│   └── build_engine.py     # Interactive & CLI TensorRT engine builder and ONNX exporter
├── src/
│   ├── database.cpp        # SQLite schema creation & aggregate queries
│   ├── detector.cpp        # TensorRT 11 C++ execution, ONNX fallback, and NMS
│   ├── tracker.cpp         # Frame-to-frame tracking & lifecycle state machine
│   └── zoneMonitor.cpp     # Point-in-polygon math & alert rendering
├── tests/
│   └── tests.cpp           # GoogleTest concurrency, inference, and compliance suite
├── CMakeLists.txt          # Unified build script with dynamic RPATH & CUDA discovery
└── main.cpp                # Decoupled Producer-Consumer pipeline entry point
```
