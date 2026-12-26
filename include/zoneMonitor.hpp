#pragma once

#include "tracker.hpp"
#include <unordered_map>
#include <vector>

struct ZoneAlert {
    int track_id{-1};
    std::string class_name{};
    float dwell_time_seconds{};
    bool is_flagged{false}; // True if object exceeded minimum dwell time
};

struct ZoneConfig {
    float min_dwell_time_seconds{3.0f}; // Default 3.0 seconds, configurable
    std::vector<cv::Point> polygon_points{}; // Polygon zone boundary vertices
    float grace_period_seconds{0.75f};  // Grace period window to bridge momentary occlusions / detection dropouts
};

class ZoneMonitor {
public:
    explicit ZoneMonitor(ZoneConfig config = ZoneConfig{});
    ~ZoneMonitor() = default;

    // Checks tracks against the zone using wall-clock time (live camera / legacy convenience)
    std::vector<ZoneAlert> update(const std::vector<TrackedObject>& tracks);

    // Checks tracks against the zone using explicit video stream timestamp (in seconds)
    std::vector<ZoneAlert> update(const std::vector<TrackedObject>& tracks, double stream_time_seconds);

    // Draws polygon and violation alerts onto the frame
    void draw_zone(cv::Mat& frame, const std::vector<ZoneAlert>& alerts) const;

    void set_min_dwell_time(float seconds) { config_.min_dwell_time_seconds = seconds; }
    void set_polygon(const std::vector<cv::Point>& pts) { config_.polygon_points = pts; }
    void set_grace_period(float seconds) { config_.grace_period_seconds = seconds; }

private:
    ZoneConfig config_;
    // track_id -> stream timestamp (seconds) when object was first detected inside polygon
    std::unordered_map<int, double> entry_timestamps_;
    // track_id -> stream timestamp (seconds) when object was last observed inside polygon
    std::unordered_map<int, double> last_seen_timestamps_;
};