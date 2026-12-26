# AGENTS.md

Guidance for AI coding agents working in the **EdgeStream** repository.

## 1. Project Overview

**EdgeStream** is an asynchronous, multi-threaded **C++20** edge video analytics engine. It decouples camera/video ingestion from hardware-accelerated object detection, multi-object tracking, spatial-temporal geofence compliance, and asynchronous SQLite3 operational telemetry.

### Core Pipeline Flow
1. **Producer (`main.cpp`)**: Reads frames from video files or cameras (`cv::VideoCapture`) on a background thread, attaches monotonic stream timestamps (`FramePacket { cv::Mat frame; double stream_time_sec; }`), and pushes them into a bounded, lossy `RingBuffer<FramePacket>`. Supports paced (`realtime_pacing: true`) and uncapped (`realtime_pacing: false` / `--uncapped`) ingestion modes.
2. **RingBuffer (`include/ringBuffer.hpp`)**: Pre-allocated circular buffer with atomic **drop-oldest** eviction when full, preventing host OOMs and keeping consumer latency bounded.
3. **Detector (`include/detector.hpp`, `src/detector.cpp`)**: 3-tier inference engine with automatic fallback and compile-time `EDGESTREAM_HAS_CUDA` / `EDGESTREAM_HAS_TENSORRT` guards:
   - **Stage 1**: Native NVIDIA TensorRT 11 C++ `.engine` plans (`enqueueV3` + `cudaMemcpyAsync`)
   - **Stage 2**: ONNX Runtime with NVIDIA CUDA Execution Provider (`FP32` / `FP16`)
   - **Stage 3**: ONNX CPU fallback via OpenCV DNN / ORT CPU
   - Supports both **YOLOv8** (`[1, 84, 8400]` + NMS) and **RT-DETR-l** (`[1, 300, 84]`, NMS-free) via `model.architecture` (`"AUTO"`, `"YOLO"`, `"RTDETR"`).
4. **Tracking (`include/byteTracker.hpp`, `include/kalmanFilter.hpp`, `include/tracker.hpp`)**:
   - **Default (`"BYTETRACK"`)**: `ByteTracker` two-stage association (high-confidence + low-confidence recovery) paired with an 8-state `[cx, cy, a, h, vx, vy, va, vh]` constant-velocity `KalmanFilter`.
   - **Legacy (`"IOU"`)**: Greedy IoU `Tracker` with occlusion coasting (`max_coast_frames`, `max_lost_frames`), also configured from `tracker_configs`.
5. **ZoneMonitor (`include/zoneMonitor.hpp`, `src/zoneMonitor.cpp`)**: Raycasting point-in-polygon geofence evaluator using stream timestamps (`update(tracks, stream_time_seconds)`) with dwell-time thresholds and a temporal grace window (`grace_period_seconds`) so loitering alerts stay accurate in `--uncapped` offline runs.
6. **Database (`include/database.hpp`, `src/database.cpp`)**: RAII SQLite3 wrapper with a dedicated background writer thread, WAL mode (`PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;`), prepared `INSERT` statements, and batched transactions (`kBatchSize = 30`). Flushes pending records on `display_telemetry_metrics()` and teardown, then removes the ephemeral `.db` file after each run.

---

## 2. Project File Structure

```text
EdgeStream/
├── .github/
│   ├── CODEOWNERS                  # Repository code ownership rules
│   └── workflows/
│       └── main.yml                # GitHub Actions CI ([run tests] / workflow_dispatch)
├── assets/                         # Sample test videos and demo GIFs
├── include/
│   ├── byteTracker.hpp             # Two-stage ByteTrack multi-object tracker interface
│   ├── database.hpp                # Async RAII SQLite3 telemetry logger interface
│   ├── detector.hpp                # 3-tier fallback inference engine (YOLO & RT-DETR-l)
│   ├── kalmanFilter.hpp            # 8-state bounding-box constant-velocity Kalman filter
│   ├── ringBuffer.hpp              # Pre-allocated bounded lossy circular buffer
│   ├── tracker.hpp                 # Greedy IoU tracker & TrackedObject definitions
│   └── zoneMonitor.hpp             # Stream-time polygon geofence & dwell-time monitor
├── models/
│   └── build_engine.py             # Interactive & CLI ONNX/TensorRT engine compiler
├── src/
│   ├── byteTracker.cpp             # ByteTrack Stage-1/Stage-2 association & coasting
│   ├── database.cpp                # Background SQLite WAL writer thread & aggregations
│   ├── detector.cpp                # TensorRT/ORT/OpenCV inference & postprocessing
│   ├── kalmanFilter.cpp            # Kalman predict/update with Joseph-form covariance
│   ├── tracker.cpp                 # Greedy IoU tracker implementation
│   └── zoneMonitor.cpp             # Point-in-polygon raycasting & grace-window logic
├── tests/
│   └── tests.cpp                   # GoogleTest suite (29 tests across 8 suites)
├── AGENTS.md                       # AI coding agent instructions and invariants
├── CMakeLists.txt                  # C++20 CMake build, CUDA/ORT/TRT discovery, RPATH
├── config.yaml                     # Runtime pipeline, model, tracker, and zone config
├── Dockerfile                      # Multi-stage Ubuntu 24.04 build & runtime image
├── LICENSE                         # Apache 2.0 license
├── main.cpp                        # Producer-Consumer entrypoint & defensive YAML loader
└── README.md                       # Project documentation and benchmarks
```

---

## 3. Build, Run & Test Commands

### Build (C++20)
```bash
# Configure Release build (-O3 -march=native)
cmake -B cmake-build-release -DCMAKE_BUILD_TYPE=Release

# Compile main pipeline and GoogleTest suite
cmake --build cmake-build-release --config Release --target main run_tests -j$(nproc)
```
Note: `CMakeLists.txt` automatically discovers CUDA Toolkit, local `./onnxruntime/onnxruntime*` (or `-DORT_ROOT=<path>` / `$ORT_ROOT`), and `./tensorrt/{include,lib}`. When CUDA or TensorRT are absent, `EDGESTREAM_HAS_CUDA` / `EDGESTREAM_HAS_TENSORRT` are omitted so CPU-only builds succeed. RPATH is configured automatically for built binaries.

### Run Pipeline
```bash
# Default settings from config.yaml
./cmake-build-release/main assets/traffic2_30fps.mp4

# Uncapped GPU saturation benchmark
./cmake-build-release/main assets/traffic2_30fps.mp4 --uncapped

# Real-time 30 FPS paced simulation, headless (no OpenCV GUI window)
./cmake-build-release/main assets/traffic2_30fps.mp4 --paced --headless
```

### Run Tests
```bash
./cmake-build-release/run_tests
```
All **29 tests** across **8 suites** (`RingBufferTest`, `RingBufferConcurrencyTest`, `DetectorTest`, `TrackerTest`, `ZoneMonitorTest`, `DatabaseTest`, `KalmanFilterTest`, `ByteTrackerTest`) must pass before finishing any code change (CPU-only CI environments run with `--gtest_filter="-DetectorTest.*"`).

### Model Engine Compilation (Python)
Activate the `dl312` virtual environment (`~/.envs/dl312`) before running Python scripts:
```bash
source ~/.envs/dl312/bin/activate
python3 models/build_engine.py --onnx models/yolov8n.onnx --precision fp16
python3 models/build_engine.py --model rtdetr-l --precision fp16
# Or interactive mode:
python3 models/build_engine.py
```

---

## 4. Coding Conventions & Invariants

1. **C++20 Standard**: Write clean, modern C++20. Prefer `[[nodiscard]]`, RAII, smart pointers, and `std::filesystem`.
2. **Resource Ownership**: `Detector` (CUDA pointers/TRT unique pointers) and `Database` (`sqlite3*`, `sqlite3_stmt*`, `std::thread`) own non-copyable resources. Keep copy/move constructors and assignment operators deleted on both.
3. **Defensive Config Parsing**: Use `yaml_get<T>` in `main.cpp` for all scalar YAML reads and validate sequence types before indexing; guard `num_producers` to `1` in single-source mode so `RingBuffer` cannot deadlock.
4. **Hot-Path Performance**: Avoid dynamic allocations inside `RingBuffer` push/pop paths and keep SQLite disk writes off the consumer thread via `Database::writer_loop()`.
5. **Logging & Console Style**:
   - Use structured prefixes: `[INFO]`, `[METRICS]`, `[WARN]`, `[FATAL]`.
   - **Do not** add banner lines made of repeated `=` characters (e.g., `======`) to stdout or documentation.
6. **Formatting**: Respect `.clang-tidy` / existing file indentation (4-space indent in C++ files, Doxygen-style `/** @brief ... */` docblocks in tests and headers).
7. **Tests & Sandbox Safety**:
   - `DatabaseTest` must write temporary SQLite files to `std::filesystem::temp_directory_path()`, not the repository root, so tests succeed even in read-only sandboxes.
   - Guard asset reads in tests with `std::filesystem::exists()` before calling `cv::imread()` or `cv::VideoCapture` so OpenCV does not emit spurious stderr warnings.
   - Preserve comments and docstrings unrelated to your changes.

---

## 5. Git & Asset Rules

- **No Model Binaries in Git**: EdgeStream does not ship weights. Keep `*.pt`, `*.onnx`, `*.engine`, `datasets/`, `database/`, and `trial.cpp` ignored via `.gitignore`.
- **Verification**: After any C++/CMake edit, rebuild `main` and `run_tests` and confirm all 29 tests pass without warnings or skipped assertions.
