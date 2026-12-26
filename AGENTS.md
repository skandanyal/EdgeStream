# AGENTS.md

Guidance for AI coding agents working in the **EdgeStream** repository.

## 1. Project Overview

**EdgeStream** is an asynchronous, multi-threaded **C++20** edge video analytics engine. It decouples camera/video ingestion from hardware-accelerated object detection, multi-object tracking, spatial-temporal geofence compliance, and SQLite3 operational telemetry.

### Core Pipeline Flow
1. **Producer (`main.cpp`)**: Reads frames from video files or cameras (`cv::VideoCapture`) on a background thread and pushes them into a bounded, lossy `RingBuffer<cv::Mat>`. Supports paced (`realtime_pacing: true`) and uncapped (`realtime_pacing: false` / `--uncapped`) ingestion modes.
2. **RingBuffer (`include/ringBuffer.hpp`)**: Pre-allocated circular buffer with atomic **drop-oldest** eviction when full, preventing host OOMs and keeping consumer latency bounded.
3. **Detector (`include/detector.hpp`, `src/detector.cpp`)**: 3-tier inference engine with automatic fallback:
   - **Stage 1**: Native NVIDIA TensorRT 11 C++ `.engine` plans (`enqueueV3` + `cudaMemcpyAsync`)
   - **Stage 2**: ONNX Runtime with NVIDIA CUDA Execution Provider (`FP32` / `FP16`)
   - **Stage 3**: ONNX CPU fallback via OpenCV DNN
4. **Tracker (`include/tracker.hpp`, `src/tracker.cpp`)**: Greedy IoU multi-object tracker with occlusion coasting (`max_coast_frames`, `max_lost_frames`).
5. **ZoneMonitor (`include/zoneMonitor.hpp`, `src/zoneMonitor.cpp`)**: Raycasting point-in-polygon geofence evaluator with dwell-time thresholds and a temporal grace window (`grace_period_seconds`) to bridge brief detection dropouts.
6. **Database (`include/database.hpp`, `src/database.cpp`)**: RAII SQLite3 wrapper recording per-frame timestamps, queue depth, FPS, and dropped frames; prints aggregate metrics on teardown and removes the ephemeral `.db` file after each run.

---

## 2. Repository Structure

| Path | Purpose |
| :--- | :--- |
| `main.cpp` | Producer-Consumer entrypoint, CLI flag parsing, HUD rendering |
| `config.yaml` | Runtime configuration (model, backend, buffer, thresholds, zone, DB) |
| `CMakeLists.txt` | CMake build (`main`, `run_tests`, optional `trials`), CUDA/ORT/TRT discovery |
| `include/` | Public headers (`detector.hpp`, `ringBuffer.hpp`, `tracker.hpp`, `zoneMonitor.hpp`, `database.hpp`) |
| `src/` | Implementations (`detector.cpp`, `tracker.cpp`, `zoneMonitor.cpp`, `database.cpp`) |
| `tests/tests.cpp` | GoogleTest suite (16 tests across 6 suites) |
| `models/build_engine.py` | Interactive & CLI tool to export/compile `.pt` or `.onnx` into TensorRT `.engine` plans |
| `assets/` | Sample videos and demo GIFs |
| `Dockerfile` | Multi-stage Ubuntu 24.04 build & runtime image |

---

## 3. Build, Run & Test Commands

### Build (C++20)
```bash
# Configure Release build (-O3 -march=native)
cmake -B cmake-build-release -DCMAKE_BUILD_TYPE=Release

# Compile main pipeline and GoogleTest suite
cmake --build cmake-build-release --config Release -j$(nproc)
```
Note: `CMakeLists.txt` automatically discovers CUDA Toolkit, local `./onnxruntime/onnxruntime*` (or `-DORT_ROOT=<path>` / `$ORT_ROOT`), and `./tensorrt/{include,lib}`. RPATH is configured automatically for built binaries.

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
All **16 tests** across 6 suites (`RingBufferTest`, `RingBufferConcurrencyTest`, `DetectorTest`, `TrackerTest`, `ZoneMonitorTest`, `DatabaseTest`) must pass before finishing any code change.

### Model Engine Compilation (Python)
Activate the `dl312` virtual environment (`~/.envs/dl312`) before running Python scripts:
```bash
source ~/.envs/dl312/bin/activate
python3 models/build_engine.py --onnx models/yolov8n.onnx --precision fp16
# Or interactive mode:
python3 models/build_engine.py
```

---

## 4. Coding Conventions & Invariants

1. **C++20 Standard**: Write clean, modern C++20. Prefer `[[nodiscard]]`, RAII, smart pointers, and `std::filesystem`.
2. **Resource Ownership**: `Detector` owns raw CUDA device pointers (`d_input_`, `d_output_`, `cuda_stream_`) and TensorRT unique pointers (`TRTDeleter`). Keep copy/move constructors and assignment operators deleted.
3. **Hot-Path Performance**: Avoid dynamic allocations inside the `RingBuffer` push/pop paths and frame processing loops where possible. Keep `RingBuffer` thread-safe under `std::mutex` + `std::condition_variable` and `std::atomic` counters.
4. **Logging & Console Style**:
   - Use structured prefixes: `[INFO]`, `[METRICS]`, `[WARN]`, `[FATAL]`.
   - **Do not** add banner lines made of repeated `=` characters (e.g., `======`) to stdout or documentation.
5. **Formatting**: Respect `.clang-tidy` / existing file indentation (4-space indent in C++ files, Doxygen-style `/** @brief ... */` docblocks in tests and headers).
6. **Tests & Sandbox Safety**:
   - `DatabaseTest` must write temporary SQLite files to `std::filesystem::temp_directory_path()`, not the repository root, so tests succeed even in read-only sandboxes.
   - Guard asset reads in tests with `std::filesystem::exists()` before calling `cv::imread()` or `cv::VideoCapture` so OpenCV does not emit spurious stderr warnings.
   - Preserve comments and docstrings unrelated to your changes.

---

## 5. Git & Asset Rules

- **No Model Binaries in Git**: EdgeStream does not ship weights. Keep `*.pt`, `*.onnx`, `*.engine`, `datasets/`, `database/`, and `trial.cpp` ignored via `.gitignore`.
- **Verification**: After any C++/CMake edit, rebuild `main` and `run_tests` and confirm all 16 tests pass without warnings or skipped assertions.
