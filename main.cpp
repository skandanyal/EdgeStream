#include <iostream>
#include <vector>
#include <chrono>
#include <thread>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>

#include "include/ringBuffer.hpp"
#include "include/database.hpp"
#include "include/detector.hpp"
#include "include/byteTracker.hpp"
#include "include/tracker.hpp"
#include "include/zoneMonitor.hpp"

struct FramePacket {
    cv::Mat frame;
    double stream_time_sec{0.0};
};

namespace {

template <typename T>
T yaml_get(const YAML::Node &node, const char *key, const T &default_val) {
    if (node && node.IsMap() && node[key] && !node[key].IsNull()) {
        return node[key].as<T>();
    }
    return default_val;
}

} // namespace

void producer(RingBuffer<FramePacket> &rb, const std::string &source, bool realtime_pacing = true) {
    cv::VideoCapture cap;
    if (source == "0") cap.open(0);
    else cap.open(source);

    if (!cap.isOpened()) {
        std::cerr << "[ERROR] Producer unable to open video source: " << source << "\n";
        rb.thread_finished();
        return;
    }

    double video_fps = cap.get(cv::CAP_PROP_FPS);
    if (video_fps <= 0.0 || video_fps > 60.0) video_fps = 30.0;
    auto frame_duration = std::chrono::milliseconds(static_cast<int>(1000.0 / video_fps));

    const bool is_live_camera = (source == "0");
    const auto stream_start = std::chrono::steady_clock::now();
    uint64_t frame_index = 0;
    double prev_stream_sec = -1.0;

    cv::Mat frame;
    while (!rb.is_stopped() && cap.read(frame)) {
        if (frame.empty()) break;

        double stream_sec = 0.0;
        if (is_live_camera) {
            stream_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - stream_start).count();
        } else {
            double pos_ms = cap.get(cv::CAP_PROP_POS_MSEC);
            if (pos_ms > 0.0 && (pos_ms / 1000.0) > prev_stream_sec) {
                stream_sec = pos_ms / 1000.0;
            } else if (prev_stream_sec < 0.0) {
                stream_sec = 0.0;
            } else {
                stream_sec = std::max(prev_stream_sec + (1.0 / video_fps),
                                      static_cast<double>(frame_index) / video_fps);
            }
        }
        prev_stream_sec = stream_sec;
        frame_index++;

        FramePacket pkt{std::move(frame), stream_sec};
        if (!rb.push(pkt, true)) break;

        // Pace the producer to match video framerate (only for video files, when pacing is enabled)
        if (realtime_pacing && !is_live_camera) {
            std::this_thread::sleep_for(frame_duration);
        }
    }

    cap.release();
    rb.thread_finished();
}

void consumer(RingBuffer<FramePacket> &rb, Database &db, const YAML::Node &config) {
    // 1. Initialize Detector with fallback (.engine -> ONNX GPU -> ONNX CPU)
    DetectorConfig det_cfg;
    const YAML::Node model_cfg = config["model"];
    det_cfg.model_path = yaml_get<std::string>(model_cfg, "path", "models/yolov8n_fp16.engine");
    det_cfg.onnx_path = yaml_get<std::string>(model_cfg, "onnx_path", "");
    det_cfg.architecture = yaml_get<std::string>(model_cfg, "architecture", "AUTO");
    det_cfg.backend = yaml_get<std::string>(model_cfg, "backend", "AUTO");
    det_cfg.use_cuda = (det_cfg.backend != "CPU");

    const YAML::Node img_cfg = config["image_configs"];
    det_cfg.input_width = yaml_get<int>(img_cfg, "image_width", 640);
    det_cfg.input_height = yaml_get<int>(img_cfg, "image_height", 640);

    const YAML::Node pipe_cfg = config["pipeline_configs"];
    det_cfg.score_threshold = yaml_get<float>(pipe_cfg, "score_threshold", 0.30f);
    det_cfg.nms_threshold = yaml_get<float>(pipe_cfg, "nms_threshold", 0.45f);
    det_cfg.confidence_threshold = yaml_get<float>(pipe_cfg, "confidence_threshold", 0.30f);

    // 2. Initialize Tracker (ByteTrack + KalmanFilter by default, or legacy IoU)
    const YAML::Node tcfg = config["tracker_configs"];
    std::string tracker_algo = yaml_get<std::string>(tcfg, "algorithm", "BYTETRACK");
    ByteTrackConfig byte_cfg;
    byte_cfg.high_thresh = yaml_get<float>(tcfg, "high_thresh", 0.50f);
    byte_cfg.low_thresh = yaml_get<float>(tcfg, "low_thresh", 0.10f);
    byte_cfg.match_thresh = yaml_get<float>(tcfg, "match_thresh", 0.30f);
    byte_cfg.track_buffer = yaml_get<int>(tcfg, "track_buffer", 30);
    byte_cfg.max_coast_frames = yaml_get<int>(tcfg, "max_coast_frames", 3);
    byte_cfg.min_box_area = yaml_get<float>(tcfg, "min_box_area", 10.0f);
    byte_cfg.kalman_config.std_weight_position = yaml_get<float>(tcfg, "kalman_position_weight", 0.05f);
    byte_cfg.kalman_config.std_weight_velocity = yaml_get<float>(tcfg, "kalman_velocity_weight", 0.00625f);

    const bool use_bytetrack = (tracker_algo != "IOU");
    if (use_bytetrack) {
        // Ensure low-confidence boxes reach ByteTracker for Stage-2 occlusion recovery
        if (det_cfg.confidence_threshold > byte_cfg.low_thresh ||
            det_cfg.score_threshold > byte_cfg.low_thresh) {
            std::cout << "[INFO] Lowering detector thresholds to " << byte_cfg.low_thresh
                      << " for ByteTrack Stage-2 association.\n";
        }
        det_cfg.confidence_threshold = std::min(det_cfg.confidence_threshold, byte_cfg.low_thresh);
        det_cfg.score_threshold = std::min(det_cfg.score_threshold, byte_cfg.low_thresh);
    }

    TrackerConfig iou_cfg;
    iou_cfg.iou_threshold = byte_cfg.match_thresh;
    iou_cfg.max_lost_frames = byte_cfg.track_buffer;
    iou_cfg.max_coast_frames = byte_cfg.max_coast_frames;

    Detector detector(det_cfg);
    ByteTracker byte_tracker(byte_cfg);
    Tracker iou_tracker(iou_cfg);

    // 3. Initialize Zone Monitor
    ZoneConfig zone_cfg;
    const YAML::Node zcfg = config["zone_configs"];
    zone_cfg.min_dwell_time_seconds = yaml_get<float>(zcfg, "min_dwell_time_seconds", 3.0f);
    zone_cfg.grace_period_seconds = yaml_get<float>(zcfg, "grace_period_seconds", 0.75f);
    if (zcfg && zcfg.IsMap() && zcfg["polygon"] && zcfg["polygon"].IsSequence()) {
        for (const auto &pt : zcfg["polygon"]) {
            if (pt.IsSequence() && pt.size() >= 2) {
                zone_cfg.polygon_points.emplace_back(pt[0].as<int>(), pt[1].as<int>());
            }
        }
    }
    ZoneMonitor zone_monitor(zone_cfg);

    // 4. Setup Scaled GUI Window (or Headless Mode for Docker / Servers)
    const std::string window_name = "EdgeStream Core Engine";
    bool is_headless = (std::getenv("DISPLAY") == nullptr) || yaml_get<bool>(pipe_cfg, "headless", false);
    if (!is_headless) {
        cv::namedWindow(window_name, cv::WINDOW_NORMAL);
        cv::resizeWindow(window_name, 1280, 720);
    } else {
        std::cout << "[INFO] Headless mode active (GUI display rendering disabled).\n";
    }

    FramePacket pkt;
    int displayed_frames = 0;
    auto last_time = std::chrono::high_resolution_clock::now();

    while (rb.pop(pkt)) {
        cv::Mat &frame = pkt.frame;
        if (frame.empty()) continue;
        displayed_frames++;

        // Calculate instantaneous FPS
        auto curr_time = std::chrono::high_resolution_clock::now();
        auto elapsed_sec = std::chrono::duration<float>(curr_time - last_time).count();
        last_time = curr_time;

        float fps = 30.0f;
        if (displayed_frames > 1 && elapsed_sec > 0.001f) {
            fps = std::min(1.0f / elapsed_sec, 120.0f); // Clamp realistic frame rate
        }

        // Pipeline: Detect -> Track -> Zone Compliance (using stream timestamp)
        auto detections = detector.detect(frame);
        auto tracks = use_bytetrack ? byte_tracker.update(detections) : iou_tracker.update(detections);
        auto alerts = zone_monitor.update(tracks, pkt.stream_time_sec);

        // Telemetry logging into SQLite
        int current_queue_size = rb.get_size();
        int dropped_frames = static_cast<int>(rb.get_dropped_count());
        db.log_frame(displayed_frames, current_queue_size, fps, dropped_frames);

        // Rendering overlays
        zone_monitor.draw_zone(frame, alerts);

        for (const auto &trk : tracks) {
            bool is_flagged = false;
            float dwell = 0.0f;
            for (const auto &alert : alerts) {
                if (alert.track_id == trk.track_id) {
                    is_flagged = alert.is_flagged;
                    dwell = alert.dwell_time_seconds;
                    break;
                }
            }

            cv::Scalar box_color = is_flagged ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0);
            cv::rectangle(frame, trk.box, box_color, 2);

            std::string label = "ID:" + std::to_string(trk.track_id) + " " + trk.class_name;
            if (dwell > 0.0f) {
                label += is_flagged ? " [FLAGGED " + cv::format("%.1fs]", dwell)
                                    : " [" + cv::format("%.1fs]", dwell) + "]";
            }
            cv::putText(frame, label, cv::Point(trk.box.x, std::max(20, trk.box.y - 5)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2);
        }

        cv::putText(frame, cv::format("%s | FPS: %.1f | Q: %d | Dropped: %d",
                    detector.get_backend_name().c_str(), fps, current_queue_size, dropped_frames),
                    cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(0, 255, 255), 2);

        if (!is_headless) {
            cv::imshow(window_name, frame);

            char key = static_cast<char>(cv::waitKey(1));
            bool window_closed = cv::getWindowProperty(window_name, cv::WND_PROP_VISIBLE) < 1;
            if (key == 27 || key == 'q' || key == 'Q' || window_closed) {
                rb.stop();
                break;
            }
        } else {
            if (displayed_frames % 30 == 0) {
                std::cout << "[INFO] Frame " << displayed_frames 
                          << " | " << detector.get_backend_name()
                          << " | Throughput: " << cv::format("%.1f", fps) << " FPS"
                          << " | Queue: " << current_queue_size 
                          << " | Dropped: " << dropped_frames << "\r" << std::flush;
            }
        }
    }

    rb.stop();
    if (!is_headless) {
        cv::destroyAllWindows();
        cv::waitKey(1);
    }
}

int main(int argc, char *argv[]) {
    std::string source = "assets/sample_video.mp4";
    bool realtime_pacing_override = false;
    bool has_pacing_override = false;
    bool headless_override = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--uncapped" || arg == "-u" || arg == "--benchmark") {
            realtime_pacing_override = false;
            has_pacing_override = true;
        } else if (arg == "--paced" || arg == "-p") {
            realtime_pacing_override = true;
            has_pacing_override = true;
        } else if (arg == "--headless" || arg == "--no-gui") {
            headless_override = true;
        } else if (!arg.empty() && arg[0] != '-') {
            source = arg;
        }
    }

    try {
        YAML::Node config;
        if (std::filesystem::exists("config.yaml")) {
            config = YAML::LoadFile("config.yaml");
        } else {
            std::cerr << "[WARN] config.yaml not found; using built-in default configuration.\n";
        }

        bool realtime_pacing = yaml_get<bool>(config["pipeline_configs"], "realtime_pacing", false);
        if (has_pacing_override) {
            realtime_pacing = realtime_pacing_override;
        }

        if (headless_override) {
            config["pipeline_configs"]["headless"] = true;
        }

        std::cout << "[INFO] Video Source:   " << source << "\n";
        std::cout << "[INFO] Ingestion Mode: "
                  << (realtime_pacing ? "Real-Time Camera Simulation (30 FPS paced)"
                                      : "Uncapped Benchmark Mode (Full GPU Saturation)")
                  << "\n";

        std::string db_path = yaml_get<std::string>(config["database"], "path", "database/EdgeStream_data.db");

        // Read buffer parameters dynamically from config.yaml at runtime
        size_t capacity = yaml_get<size_t>(config["buffer_configs"], "capacity", 50);
        int num_producers = yaml_get<int>(config["buffer_configs"], "num_producers", 1);
        if (num_producers != 1) {
            std::cerr << "[WARN] buffer_configs.num_producers is set to " << num_producers
                      << ", but single-source mode spawns 1 producer; clamping to 1 to prevent consumer deadlock.\n";
            num_producers = 1;
        }

        RingBuffer<FramePacket> rb(capacity, num_producers);

        auto start_time = std::chrono::high_resolution_clock::now();
        {
            Database db(db_path);

            // Producer runs asynchronously on background thread
            std::thread prod(producer, std::ref(rb), std::cref(source), realtime_pacing);

            // Consumer runs on main thread (handles GPU inference and GUI event loop)
            consumer(std::ref(rb), std::ref(db), config);

            prod.join();

            auto end_time = std::chrono::high_resolution_clock::now();
            auto exit_latency_us = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();

            std::cout << "\n[METRICS] Final Pipeline Telemetry Summary\n";
            db.display_telemetry_metrics();
            std::cout << "  Thread Exit Latency: " << std::fixed << std::setprecision(2)
                      << (exit_latency_us / 1000.0) << " ms (" << exit_latency_us << " us)\n\n";
        } // Database is closed cleanly here via RAII destructor

        // Delete the database file so every run starts with clean, isolated metrics
        std::error_code ec;
        if (std::filesystem::remove(db_path, ec)) {
            std::cout << "[INFO] Reset ephemeral telemetry database (" << db_path << ").\n";
        }

    } catch (const std::exception &e) {
        std::cerr << "[FATAL] " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
