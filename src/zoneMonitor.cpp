#include "../include/zoneMonitor.hpp"
#include <algorithm>
#include <chrono>
#include <unordered_set>

ZoneMonitor::ZoneMonitor(ZoneConfig config)
    : config_(std::move(config)) {}

std::vector<ZoneAlert> ZoneMonitor::update(const std::vector<TrackedObject>& tracks) {
    double wall_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
    return update(tracks, wall_sec);
}

std::vector<ZoneAlert> ZoneMonitor::update(const std::vector<TrackedObject>& tracks, double stream_time_seconds) {
    std::vector<ZoneAlert> active_alerts;
    std::unordered_set<int> present_in_zone_ids;

    if (config_.polygon_points.size() < 3) {
        return active_alerts; // Need at least 3 points for a valid polygon
    }

    for (const auto& track : tracks) {
        // Dual-anchor check: Evaluate both bottom-center (footpoint) and centroid to prevent boundary flicker
        cv::Point2f foot_point(
            static_cast<float>(track.box.x + track.box.width / 2.0f),
            static_cast<float>(track.box.y + track.box.height)
        );
        cv::Point2f center_point(
            static_cast<float>(track.box.x + track.box.width / 2.0f),
            static_cast<float>(track.box.y + track.box.height / 2.0f)
        );

        // cv::pointPolygonTest: returns >= 0 if inside or on edge
        double dist_foot = cv::pointPolygonTest(config_.polygon_points, foot_point, false);
        double dist_center = cv::pointPolygonTest(config_.polygon_points, center_point, false);

        if (dist_foot >= 0.0 || dist_center >= 0.0) {
            present_in_zone_ids.insert(track.track_id);

            // Record entry timestamp if newly entered or previously purged
            if (entry_timestamps_.find(track.track_id) == entry_timestamps_.end()) {
                entry_timestamps_[track.track_id] = stream_time_seconds;
            }
            last_seen_timestamps_[track.track_id] = stream_time_seconds;

            float elapsed_sec = std::max(
                0.0f,
                static_cast<float>(stream_time_seconds - entry_timestamps_[track.track_id])
            );

            ZoneAlert alert;
            alert.track_id = track.track_id;
            alert.class_name = track.class_name;
            alert.dwell_time_seconds = elapsed_sec;
            alert.is_flagged = (elapsed_sec >= config_.min_dwell_time_seconds);

            active_alerts.push_back(alert);
        }
    }

    // Clean up tracks that left the polygon and exceeded the grace window
    for (auto it = entry_timestamps_.begin(); it != entry_timestamps_.end(); ) {
        int track_id = it->first;
        if (present_in_zone_ids.find(track_id) == present_in_zone_ids.end()) {
            auto last_seen_it = last_seen_timestamps_.find(track_id);
            if (last_seen_it != last_seen_timestamps_.end()) {
                float absent_sec = std::max(
                    0.0f,
                    static_cast<float>(stream_time_seconds - last_seen_it->second)
                );
                if (absent_sec >= config_.grace_period_seconds) {
                    last_seen_timestamps_.erase(last_seen_it);
                    it = entry_timestamps_.erase(it);
                    continue;
                }
            } else {
                it = entry_timestamps_.erase(it);
                continue;
            }
        }
        ++it;
    }

    return active_alerts;
}

void ZoneMonitor::draw_zone(cv::Mat& frame, const std::vector<ZoneAlert>& alerts) const {
    if (config_.polygon_points.size() < 3) return;

    // Determine if any object in zone is currently FLAGGED
    bool violation = false;
    for (const auto& alert : alerts) {
        if (alert.is_flagged) {
            violation = true;
            break;
        }
    }

    // Green if compliant, Red if loitering violation
    cv::Scalar zone_color = violation ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0);

    const cv::Point* pts_ptr = config_.polygon_points.data();
    int npts = static_cast<int>(config_.polygon_points.size());
    cv::polylines(frame, &pts_ptr, &npts, 1, true, zone_color, 2);

    // Overlay zone banner
    std::string banner = violation ? "[ALERT] RESTRICTED ZONE VIOLATION!" : "RESTRICTED ZONE (SAFE)";
    cv::putText(frame, banner, cv::Point(config_.polygon_points[0].x, std::max(25, config_.polygon_points[0].y - 10)),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, zone_color, 2);
}
