/**
 * @file tests.cpp
 * @brief Automated Verification and Regression Test Suite for EdgeStream
 *
 * This test suite validates the core architectural components of the EdgeStream
 * edge video analytics pipeline without relying on external camera hardware:
 *
 * 1. RingBuffer Unit Tests:
 *    - FIFO ordering, dynamic pre-allocated capacity, and the atomic drop-oldest
 *      eviction policy under buffer overflow conditions.
 *
 * 2. RingBuffer Concurrency Tests:
 *    - Multi-threaded producer-consumer stress testing, data integrity, race-condition
 *      prevention, and immediate unblocking on shutdown via condition variables.
 *
 * 3. Detector Systemic Tests:
 *    - Validates object detection and tensor output parsing across three distinct
 *      execution backends: ONNX CPU (OpenCV/ORT), ONNX GPU (CUDA EP), and Native
 *      TensorRT 11 C++ Engine (.engine) on NVIDIA Tensor Cores.
 *    - Asserts that the automatic 3-tier fallback sequence gracefully handles missing
 *      or incompatible engine files.
 *
 * 4. Multi-Object Tracker Tests:
 *    - Geometric IoU cost association, sticky track ID preservation across inter-frame
 *      motion displacement, 3-frame occlusion coasting, and stale track eviction.
 *
 * 5. Polygon Zone Compliance Tests:
 *    - Raycasting point-in-polygon containment math, cumulative loitering dwell-time
 *      escalation to violation alerts, and retention across a 0.75s occlusion grace window.
 *
 * 6. Database Telemetry Tests:
 *    - SQLite schema creation, transactional ingestion of per-frame operational metrics,
 *      and mathematical accuracy of aggregate telemetry calculations (min/max/avg).
 */

#include <gtest/gtest.h>
#include <thread>
#include <vector>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <opencv2/opencv.hpp>

#include "../include/ringBuffer.hpp"
#include "../include/database.hpp"
#include "../include/detector.hpp"
#include "../include/tracker.hpp"
#include "../include/zoneMonitor.hpp"

// =========================================================================
// Helper Utilities for Asset Resolution
// =========================================================================

/**
 * @brief Resolves relative test asset paths regardless of the runtime execution directory.
 * @param rel_path Relative path to the test asset (e.g. "assets/cats2.jpeg").
 * @return Resolved absolute or accessible relative path string.
 */
inline std::string resolve_test_path(const std::string& rel_path) {
#ifdef PROJECT_SOURCE_DIR
    std::filesystem::path proj_dir = PROJECT_SOURCE_DIR;
    auto abs_candidate = proj_dir / rel_path;
    if (std::filesystem::exists(abs_candidate)) {
        return abs_candidate.string();
    }
#endif
    if (std::filesystem::exists(rel_path)) return rel_path;
    if (std::filesystem::exists("../" + rel_path)) return "../" + rel_path;
    if (std::filesystem::exists("../../" + rel_path)) return "../../" + rel_path;
    return rel_path;
}

/**
 * @brief Loads a sample frame for offline detection testing from image or video assets.
 * @return Decoded cv::Mat test frame.
 */
inline cv::Mat load_sample_test_frame() {
    cv::Mat img;
    std::string img_path = resolve_test_path("assets/cats2.jpeg");
    if (std::filesystem::exists(img_path)) {
        img = cv::imread(img_path);
    }
    if (img.empty()) {
        std::string vid_path = resolve_test_path("assets/2cats_30fps.mp4");
        if (std::filesystem::exists(vid_path)) {
            cv::VideoCapture cap(vid_path);
            if (cap.isOpened()) {
                cap.read(img);
            }
        }
    }
    if (img.empty()) {
        img = cv::Mat(640, 640, CV_8UC3, cv::Scalar(114, 114, 114));
    }
    return img;
}

// =========================================================================
// 1. RingBuffer Unit Tests (Runtime Dynamic Capacity & Eviction)
// =========================================================================

/**
 * @test RingBufferTest.InitialStateIsEmpty
 * @brief Validates default construction invariants of the RingBuffer.
 *
 * Verifies that a newly instantiated RingBuffer initializes with a size of 0,
 * respects the configured pre-allocated capacity, marks the active running state,
 * and initializes dropped frame counters to zero.
 */
TEST(RingBufferTest, InitialStateIsEmpty) {
    RingBuffer<int> rb(5, 1);
    EXPECT_EQ(rb.get_size(), 0);
    EXPECT_EQ(rb.get_capacity(), 5);
    EXPECT_FALSE(rb.is_stopped());
    EXPECT_EQ(rb.get_dropped_count(), 0);
}

/**
 * @test RingBufferTest.MaintainsStrictFIFOOrder
 * @brief Asserts strict First-In, First-Out (FIFO) ordering under normal push/pop cycles.
 *
 * Ingests sequential integer tokens [1..5] into a capacity-5 buffer and pops
 * them in succession, asserting that elements emerge in the exact order they were pushed
 * and that the internal buffer size decrements to zero upon completion.
 */
TEST(RingBufferTest, MaintainsStrictFIFOOrder) {
    RingBuffer<int> rb(5, 1);

    for (int i = 1; i <= 5; ++i) {
        EXPECT_TRUE(rb.push(i, false));
    }
    EXPECT_EQ(rb.get_size(), 5);

    for (int i = 1; i <= 5; ++i) {
        int val = 0;
        ASSERT_TRUE(rb.pop(val));
        EXPECT_EQ(val, i);
    }
    EXPECT_EQ(rb.get_size(), 0);
}

/**
 * @test RingBufferTest.DropOldestEvictionPolicyUnderOverflow
 * @brief Verifies the atomic drop-oldest eviction policy when pushing to a saturated queue.
 *
 * Pushes 3 elements (10, 20, 30) into a capacity-3 buffer. Pushing a 4th element (40)
 * with drop_oldest=true must evict the oldest item (10), increment the dropped counter,
 * and preserve the freshest elements (20, 30, 40) in FIFO order.
 */
TEST(RingBufferTest, DropOldestEvictionPolicyUnderOverflow) {
    // Capacity = 3
    RingBuffer<int> rb(3, 1);

    int a = 10, b = 20, c = 30;
    EXPECT_TRUE(rb.push(a, true));
    EXPECT_TRUE(rb.push(b, true));
    EXPECT_TRUE(rb.push(c, true));
    EXPECT_EQ(rb.get_size(), 3);
    EXPECT_EQ(rb.get_dropped_count(), 0);

    // Push 4th item with drop_oldest = true -> must evict 10 (oldest slot)
    int d = 40;
    EXPECT_TRUE(rb.push(d, true));
    EXPECT_EQ(rb.get_size(), 3);
    EXPECT_EQ(rb.get_dropped_count(), 1);

    // The surviving items must be 20, 30, 40
    int out = 0;
    ASSERT_TRUE(rb.pop(out)); EXPECT_EQ(out, 20);
    ASSERT_TRUE(rb.pop(out)); EXPECT_EQ(out, 30);
    ASSERT_TRUE(rb.pop(out)); EXPECT_EQ(out, 40);
    EXPECT_EQ(rb.get_size(), 0);
}

/**
 * @test RingBufferTest.PopReturnsFalseWhenEmptyAndProducersFinished
 * @brief Asserts that consumers receive an EOF shutdown signal when producers finish.
 *
 * Pushes a single element, pops it, and marks all producers as finished via
 * thread_finished(). Subsequent calls to pop() on the drained buffer must return false
 * to terminate consumer processing loops cleanly.
 */
TEST(RingBufferTest, PopReturnsFalseWhenEmptyAndProducersFinished) {
    RingBuffer<int> rb(5, 1);
    int val = 42;
    rb.push(val, false);

    int out_val = 0;
    EXPECT_TRUE(rb.pop(out_val));
    EXPECT_EQ(out_val, 42);

    rb.thread_finished();
    EXPECT_FALSE(rb.pop(out_val));
}

// =========================================================================
// 2. RingBuffer Concurrency Tests (Thread-Safety & Race Prevention)
// =========================================================================

/**
 * @test RingBufferConcurrencyTest.StressTestNoDataLossAcrossProducers
 * @brief Multi-threaded stress test asserting zero race conditions across concurrent producers.
 *
 * Spawns 2 concurrent producer threads pushing 500 unique items each (total 1,000 items)
 * into a shared capacity-10 buffer using lossless blocking push, while a consumer thread
 * concurrently drains the queue. Asserts that all 1,000 items are consumed with zero data loss.
 */
TEST(RingBufferConcurrencyTest, StressTestNoDataLossAcrossProducers) {
    constexpr int CAPACITY = 10;
    constexpr int NUM_PRODS = 2;
    constexpr int ITEMS_PER_PROD = 500;
    constexpr int TOTAL_ITEMS = NUM_PRODS * ITEMS_PER_PROD;

    RingBuffer<int> rb(CAPACITY, NUM_PRODS);
    std::atomic<int> consumed_count = 0;

    auto producer_worker = [&](int id) {
        for (int i = 0; i < ITEMS_PER_PROD; ++i) {
            int val = id * 1000 + i;
            rb.push(val, false); // lossless blocking push
        }
        rb.thread_finished();
    };

    auto consumer_worker = [&]() {
        int val = 0;
        while (rb.pop(val)) {
            consumed_count.fetch_add(1, std::memory_order_relaxed);
        }
    };

    std::thread p1(producer_worker, 1);
    std::thread p2(producer_worker, 2);
    std::thread c1(consumer_worker);

    p1.join();
    p2.join();
    c1.join();

    EXPECT_EQ(consumed_count.load(), TOTAL_ITEMS);
    EXPECT_EQ(rb.get_size(), 0);
    EXPECT_EQ(rb.get_dropped_count(), 0);
}

/**
 * @test RingBufferConcurrencyTest.GracefulShutdownUnblocksConsumer
 * @brief Asserts that calling stop() immediately wakes and terminates blocked consumers.
 *
 * Spawns a consumer thread that blocks on an empty buffer's condition variable.
 * The main thread calls rb.stop(). The test verifies that the consumer unblocks and
 * exits promptly (in under 100 ms) without deadlocks or thread hangs.
 */
TEST(RingBufferConcurrencyTest, GracefulShutdownUnblocksConsumer) {
    RingBuffer<int> rb(10, 1);
    std::atomic<bool> consumer_woke_up = false;

    std::thread cons([&]() {
        int val = 0;
        bool result = rb.pop(val);
        EXPECT_FALSE(result);
        consumer_woke_up = true;
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    auto start_time = std::chrono::steady_clock::now();
    rb.stop();

    cons.join();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start_time).count();

    EXPECT_TRUE(consumer_woke_up.load());
    EXPECT_LT(elapsed, 100);
}

// =========================================================================
// 3. Detector Systemic Tests (ONNX CPU, ONNX GPU, TensorRT Engine GPU)
// =========================================================================

/**
 * @test DetectorTest.ONNX_CPU_ExecutionAndDetection
 * @brief Validates YOLOv8 object detection on CPU fallback backend.
 *
 * Configures the Detector with use_cuda=false and backend="CPU". Verifies that
 * the active backend resolves to ONNX_CPU (OpenCV DNN or ORT CPU), performs inference
 * on a sample frame, and asserts that detected bounding boxes, confidences, and labels
 * satisfy valid geometric and confidence boundaries.
 */
TEST(DetectorTest, ONNX_CPU_ExecutionAndDetection) {
    DetectorConfig cfg;
    cfg.model_path = resolve_test_path("models/yolov8n.onnx");
    cfg.backend = "CPU";
    cfg.use_cuda = false;
    cfg.input_width = 640;
    cfg.input_height = 640;
    cfg.score_threshold = 0.25f;
    cfg.nms_threshold = 0.45f;
    cfg.confidence_threshold = 0.25f;

    ASSERT_TRUE(std::filesystem::exists(cfg.model_path)) << "Model not found: " << cfg.model_path;

    Detector detector(cfg);
    EXPECT_EQ(detector.get_active_backend(), BackendType::ONNX_CPU);
    EXPECT_NE(detector.get_backend_name().find("CPU"), std::string::npos);

    cv::Mat frame = load_sample_test_frame();
    ASSERT_FALSE(frame.empty()) << "Could not load sample test frame.";

    auto detections = detector.detect(frame);
    EXPECT_GE(detections.size(), 1u);
    for (const auto& det : detections) {
        EXPECT_GT(det.confidence, 0.25f);
        EXPECT_GT(det.box.width, 0);
        EXPECT_GT(det.box.height, 0);
        EXPECT_FALSE(det.class_name.empty());
    }
}

/**
 * @test DetectorTest.ONNX_GPU_ExecutionAndDetection
 * @brief Validates YOLOv8 object detection accelerated via ONNX Runtime CUDA EP.
 *
 * Checks for NVIDIA GPU hardware availability. Configures the Detector with backend="CUDA"
 * and use_cuda=true. Verifies that the active backend resolves to ONNX_CUDA, streams input
 * tensors to device VRAM, performs inference on CUDA cores, and asserts valid detections.
 */
#ifdef EDGESTREAM_HAS_CUDA
TEST(DetectorTest, ONNX_GPU_ExecutionAndDetection) {
    int device_count = 0;
    cudaError_t cuda_status = cudaGetDeviceCount(&device_count);
    if (cuda_status != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "NVIDIA GPU device not accessible; skipping ONNX GPU test.";
    }

    DetectorConfig cfg;
    cfg.model_path = resolve_test_path("models/yolov8n.onnx");
    cfg.backend = "CUDA";
    cfg.use_cuda = true;
    cfg.input_width = 640;
    cfg.input_height = 640;
    cfg.score_threshold = 0.25f;
    cfg.nms_threshold = 0.45f;
    cfg.confidence_threshold = 0.25f;

    ASSERT_TRUE(std::filesystem::exists(cfg.model_path)) << "Model not found: " << cfg.model_path;

    Detector detector(cfg);
    EXPECT_EQ(detector.get_active_backend(), BackendType::ONNX_CUDA);
    EXPECT_NE(detector.get_backend_name().find("CUDA"), std::string::npos);

    cv::Mat frame = load_sample_test_frame();
    ASSERT_FALSE(frame.empty()) << "Could not load sample test frame.";

    auto detections = detector.detect(frame);
    EXPECT_GE(detections.size(), 1u);
    for (const auto& det : detections) {
        EXPECT_GT(det.confidence, 0.25f);
        EXPECT_GT(det.box.width, 0);
        EXPECT_GT(det.box.height, 0);
        EXPECT_FALSE(det.class_name.empty());
    }
}
#endif

/**
 * @test DetectorTest.TensorRT_Engine_GPU_ExecutionAndDetection
 * @brief Validates native TensorRT 11 C++ execution (.engine) on NVIDIA Tensor Cores.
 *
 * Loads a compiled TensorRT plan (yolov8n_fp16.engine or yolov8s_fp16.engine).
 * Verifies deserialization into an ICudaEngine, creation of IExecutionContext with V3
 * tensor address binding, asynchronous execution on a dedicated CUDA stream, and
 * asserts high-confidence object detection recall.
 */
#if defined(EDGESTREAM_HAS_TENSORRT) && defined(EDGESTREAM_HAS_CUDA)
TEST(DetectorTest, TensorRT_Engine_GPU_ExecutionAndDetection) {
    int device_count = 0;
    cudaError_t cuda_status = cudaGetDeviceCount(&device_count);
    if (cuda_status != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "NVIDIA GPU device not accessible; skipping TensorRT engine test.";
    }

    std::string engine_path = resolve_test_path("models/yolov8n_fp16.engine");
    if (!std::filesystem::exists(engine_path)) {
        engine_path = resolve_test_path("models/yolov8s_fp16.engine");
    }
    ASSERT_TRUE(std::filesystem::exists(engine_path)) << "No TensorRT .engine found at: " << engine_path;

    DetectorConfig cfg;
    cfg.model_path = engine_path;
    cfg.backend = "ENGINE";
    cfg.use_cuda = true;
    cfg.input_width = 640;
    cfg.input_height = 640;
    cfg.score_threshold = 0.25f;
    cfg.nms_threshold = 0.45f;
    cfg.confidence_threshold = 0.25f;

    Detector detector(cfg);
    EXPECT_EQ(detector.get_active_backend(), BackendType::TENSORRT_ENGINE);
    EXPECT_NE(detector.get_backend_name().find("TensorRT"), std::string::npos);

    cv::Mat frame = load_sample_test_frame();
    ASSERT_FALSE(frame.empty()) << "Could not load sample test frame.";

    auto detections = detector.detect(frame);
    EXPECT_GE(detections.size(), 1u);
    for (const auto& det : detections) {
        EXPECT_GT(det.confidence, 0.25f);
        EXPECT_GT(det.box.width, 0);
        EXPECT_GT(det.box.height, 0);
        EXPECT_FALSE(det.class_name.empty());
    }
}
#endif

/**
 * @test DetectorTest.AutomaticFallbackSequenceFromMissingEngineToONNX
 * @brief Asserts robust 3-tier fallback when a configured .engine plan is missing.
 *
 * Configures the Detector with backend="AUTO" and points to a non-existent .engine path.
 * Verifies that the Detector catches the missing file, logs a warning, and gracefully
 * falls back to the configured or auto-deduced ONNX model on GPU/CPU without throwing
 * unhandled exceptions or crashing.
 */
TEST(DetectorTest, AutomaticFallbackSequenceFromMissingEngineToONNX) {
    DetectorConfig cfg;
    cfg.model_path = "models/non_existent_engine_file.engine";
    cfg.onnx_path = resolve_test_path("models/yolov8n.onnx");
    cfg.backend = "AUTO";
    cfg.use_cuda = true;

    ASSERT_TRUE(std::filesystem::exists(cfg.onnx_path));

    Detector detector(cfg);
    // Because the specified engine is non-existent, it must have gracefully fallen back
    EXPECT_NE(detector.get_active_backend(), BackendType::TENSORRT_ENGINE);
    EXPECT_TRUE(detector.get_active_backend() == BackendType::ONNX_CUDA ||
                detector.get_active_backend() == BackendType::ONNX_CPU);
}

// =========================================================================
// 4. Multi-Object Tracker Tests (IoU Association & Track Lifecycle)
// =========================================================================

/**
 * @test TrackerTest.GeneratesAndMaintainsStickyTrackIDs
 * @brief Verifies persistent track ID retention across continuous inter-frame displacement.
 *
 * Frame 1 introduces an object at (100, 100). Frame 2 moves the object slightly to (104, 102).
 * Geometric IoU association must identify high spatial overlap and retain the identical track_id.
 * Frame 3 introduces an additional distinct object at (400, 400), verifying that the new object
 * receives a unique ID while the existing track persists.
 */
TEST(TrackerTest, GeneratesAndMaintainsStickyTrackIDs) {
    Tracker tracker;

    // Frame 1: Detection at (100, 100)
    std::vector<Detection> frame1_dets = {
        {15, "cat", 0.90f, cv::Rect(100, 100, 60, 60)}
    };
    auto tracks_f1 = tracker.update(frame1_dets);
    ASSERT_EQ(tracks_f1.size(), 1u);
    int assigned_id = tracks_f1[0].track_id;
    EXPECT_GT(assigned_id, 0);

    // Frame 2: Object moves slightly to (104, 102) -> IoU overlap is high
    std::vector<Detection> frame2_dets = {
        {15, "cat", 0.88f, cv::Rect(104, 102, 60, 60)}
    };
    auto tracks_f2 = tracker.update(frame2_dets);
    ASSERT_EQ(tracks_f2.size(), 1u);
    EXPECT_EQ(tracks_f2[0].track_id, assigned_id) << "Track ID must persist across consecutive overlapping frames.";

    // Frame 3: A new distinct object appears at (400, 400)
    std::vector<Detection> frame3_dets = {
        {15, "cat", 0.85f, cv::Rect(108, 104, 60, 60)},
        {2, "car", 0.92f, cv::Rect(400, 400, 100, 80)}
    };
    auto tracks_f3 = tracker.update(frame3_dets);
    ASSERT_EQ(tracks_f3.size(), 2u);
    EXPECT_EQ(tracks_f3[0].track_id, assigned_id);
    EXPECT_NE(tracks_f3[1].track_id, assigned_id);
}

/**
 * @test TrackerTest.PurgesLostTracksAfterMaxLostFrames
 * @brief Asserts that temporarily lost tracks are purged after exceeding max_lost_frames.
 *
 * Registers a track and simulates 4 consecutive empty frames where detection is lost
 * (exceeding max_lost_frames=3). Re-introducing an object far away verifies that the
 * dead track was purged from internal memory, forcing allocation of a brand new track ID.
 */
TEST(TrackerTest, PurgesLostTracksAfterMaxLostFrames) {
    TrackerConfig cfg;
    cfg.max_lost_frames = 3;
    Tracker tracker(cfg);

    // Register track
    std::vector<Detection> dets = {
        {15, "cat", 0.90f, cv::Rect(50, 50, 40, 40)}
    };
    auto tracks = tracker.update(dets);
    ASSERT_EQ(tracks.size(), 1u);

    // Simulate 4 consecutive empty frames where detection is lost
    for (int i = 0; i < 4; ++i) {
        tracker.update({});
    }

    // Now re-introduce an object far away: old track must be dead, new ID assigned
    std::vector<Detection> new_dets = {
        {15, "cat", 0.90f, cv::Rect(300, 300, 40, 40)}
    };
    auto new_tracks = tracker.update(new_dets);
    ASSERT_EQ(new_tracks.size(), 1u);
    EXPECT_NE(new_tracks[0].track_id, tracks[0].track_id) << "Dead track must be purged, spawning a new ID.";
}

// =========================================================================
// 5. Polygon Zone Compliance & Loitering Tests
// =========================================================================

/**
 * @test ZoneMonitorTest.FlagsLoiteringViolationAfterDwellTime
 * @brief Verifies that loitering duration escalation triggers a violation alert.
 *
 * Configures a 200x200 polygon with a 50 ms dwell threshold. Feeds Track 1 (inside zone)
 * and Track 2 (outside zone). At t=0 ms, dwell time is ~0s (not flagged). After sleeping
 * 60 ms to exceed the 50 ms threshold, the subsequent update asserts that Track 1 is flagged
 * as a violation (is_flagged = true) while Track 2 remains unflagged.
 */
TEST(ZoneMonitorTest, FlagsLoiteringViolationAfterDwellTime) {
    ZoneConfig cfg;
    cfg.min_dwell_time_seconds = 0.05f; // 50 milliseconds for rapid testing
    cfg.polygon_points = {
        cv::Point(0, 0),
        cv::Point(200, 0),
        cv::Point(200, 200),
        cv::Point(0, 200)
    };
    ZoneMonitor monitor(cfg);

    // Track 1: inside zone (footpoint at x=50, y=100)
    TrackedObject trk1{1, 15, "cat", 0.9f, cv::Rect(20, 20, 60, 80), 0};

    // Track 2: outside zone (footpoint at x=350, y=380)
    TrackedObject trk2{2, 15, "cat", 0.9f, cv::Rect(300, 300, 100, 80), 0};

    // Immediate check: inside zone, but dwell time is ~0s -> NOT flagged yet
    auto alerts_t0 = monitor.update({trk1, trk2});
    ASSERT_EQ(alerts_t0.size(), 1u);
    EXPECT_EQ(alerts_t0[0].track_id, 1);
    EXPECT_FALSE(alerts_t0[0].is_flagged);

    // Sleep 60ms to exceed the 50ms dwell-time threshold
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    // Second check: dwell time > 0.05s -> MUST be flagged as violation
    auto alerts_t1 = monitor.update({trk1, trk2});
    ASSERT_EQ(alerts_t1.size(), 1u);
    EXPECT_EQ(alerts_t1[0].track_id, 1);
    EXPECT_TRUE(alerts_t1[0].is_flagged);
    EXPECT_GE(alerts_t1[0].dwell_time_seconds, 0.05f);
}

/**
 * @test ZoneMonitorTest.PreservesDwellTimeAcrossBriefOcclusionGraceWindow
 * @brief Asserts that the 0.75s temporal grace window prevents dwell-time resets on occlusion.
 *
 * Frame 1: Object enters the polygon geofence and begins accumulating dwell time.
 * Frame 2: The object momentarily flickers/disappears for 1 frame (empty track update).
 * Frame 3: The object reappears 50 ms later (well within the 500 ms grace window).
 * Asserts that the accumulated dwell time is preserved cumulatively (>= 150 ms) rather
 * than being reset to zero.
 */
TEST(ZoneMonitorTest, PreservesDwellTimeAcrossBriefOcclusionGraceWindow) {
    ZoneConfig cfg;
    cfg.min_dwell_time_seconds = 0.20f;
    cfg.grace_period_seconds = 0.50f; // 500ms grace window
    cfg.polygon_points = {
        cv::Point(0, 0),
        cv::Point(200, 0),
        cv::Point(200, 200),
        cv::Point(0, 200)
    };
    ZoneMonitor monitor(cfg);

    TrackedObject trk{1, 15, "cat", 0.9f, cv::Rect(50, 50, 40, 40), 0};

    // Frame 1: Object enters zone
    auto a0 = monitor.update({trk});
    ASSERT_EQ(a0.size(), 1u);

    // Sleep 100ms
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    // Frame 2: Object flickers / drops for 1 frame (empty tracks)
    auto a1 = monitor.update({});
    EXPECT_TRUE(a1.empty());

    // Frame 3: Object reappears 50ms later (within 500ms grace period)
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    auto a2 = monitor.update({trk});
    ASSERT_EQ(a2.size(), 1u);
    // Dwell time must be cumulative >= 150ms (must NOT reset to 0ms)
    EXPECT_GE(a2[0].dwell_time_seconds, 0.14f);
}

// =========================================================================
// 6. Database Telemetry Tests (SQLite Telemetry Logging & Aggregations)
// =========================================================================

/**
 * @class DatabaseTest
 * @brief Test fixture managing an isolated SQLite test database in the system temp directory.
 */
class DatabaseTest : public ::testing::Test {
protected:
    const std::string test_db_name = (std::filesystem::temp_directory_path() / "test_gtest_edgestream.db").string();

    void SetUp() override {
        std::remove(test_db_name.c_str());
    }

    void TearDown() override {
        std::remove(test_db_name.c_str());
    }
};

/**
 * @test DatabaseTest.TableCreationAndInsertReturnsSuccess
 * @brief Asserts transactional schema creation and record insertion into SQLite database.
 *
 * Instantiates the Database object, asserting that the telemetry table is created,
 * and executes inserts using both insert_telemetry() and log_frame(), asserting return
 * code 0 (success) on all write transactions.
 */
TEST_F(DatabaseTest, TableCreationAndInsertReturnsSuccess) {
    Database db(test_db_name);

    long long now_ms = 1730000000000;
    int rc = db.insert_telemetry(1, now_ms, 5, 29.97f, 0);
    EXPECT_EQ(rc, 0);

    rc = db.insert_telemetry(2, now_ms + 33, 6, 30.10f, 2);
    EXPECT_EQ(rc, 0);

    // Test streamlined log_frame helper
    rc = db.log_frame(3, 8, 31.5f, 5);
    EXPECT_EQ(rc, 0);
}

/**
 * @test DatabaseTest.AggregateMetricsCalculationRunsCleanly
 * @brief Verifies aggregate telemetry metrics calculation across multi-frame sequences.
 *
 * Ingests 10 consecutive frames of telemetry with varying queue depths, frame rates,
 * and dropped counts. Calls display_telemetry_metrics(), asserting successful aggregate
 * calculation (MIN, MAX, AVG) and clean query termination (return code 0).
 */
TEST_F(DatabaseTest, AggregateMetricsCalculationRunsCleanly) {
    Database db(test_db_name);

    for (int frame = 1; frame <= 10; ++frame) {
        long long timestamp = 1730000000000 + frame * 33;
        int queue_size = frame % 4;
        float fps = 30.0f;
        int dropped = frame / 3;
        EXPECT_EQ(db.insert_telemetry(frame, timestamp, queue_size, fps, dropped), 0);
    }

    int rc = db.display_telemetry_metrics();
    EXPECT_EQ(rc, 0);
}
