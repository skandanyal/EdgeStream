#pragma once

#include "tracker.hpp"
#include "kalmanFilter.hpp"
#include <string>
#include <vector>

/**
 * @brief Configuration parameters for the ByteTracker multi-object tracker.
 */
struct ByteTrackConfig {
    float high_thresh{0.50f};
    float low_thresh{0.10f};
    float match_thresh{0.30f}; // Minimum IoU overlap to match
    int track_buffer{30};      // Max frames to keep lost tracks before removal
    int max_coast_frames{3};   // Max lost frames to include predicted box in output
    float min_box_area{10.0f}; // Ignore tiny noise boxes
    KalmanConfig kalman_config{};
};

/**
 * @brief Lifecycle state of an internal ByteTracker track.
 */
enum class TrackState { New = 0, Tracked, Lost, Removed };

/**
 * @brief Two-stage ByteTrack multi-object tracker with Kalman-filtered bounding boxes.
 */
class ByteTracker {
public:
    /**
     * @brief Construct a new ByteTracker with the given configuration.
     */
    explicit ByteTracker(ByteTrackConfig config = ByteTrackConfig{});
    ~ByteTracker() = default;

    /**
     * @brief Ingest detections for the current frame and return active and coasting tracks.
     */
    [[nodiscard]] std::vector<TrackedObject> update(const std::vector<Detection>& detections);

    /**
     * @brief Clear all internal tracking state and reset track IDs.
     */
    void reset();

    /**
     * @brief Compute Intersection over Union between two floating-point bounding boxes.
     */
    [[nodiscard]] static float compute_iou(const cv::Rect2f& a, const cv::Rect2f& b);

private:
    struct ByteTrack {
        int track_id{-1};
        int class_id{0};
        std::string class_name{};
        float confidence{0.0f};
        TrackState state{TrackState::New};
        int lost_frames{0};
        cv::Rect2f predicted_box{};
        KalmanFilter kalman{};
    };

    ByteTrackConfig config_;
    int next_track_id_{1};
    std::vector<ByteTrack> tracks_;
};
