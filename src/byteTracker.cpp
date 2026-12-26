#include "../include/byteTracker.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {

struct MatchCandidate {
    float iou{0.0f};
    std::size_t track_idx{0};
    std::size_t det_idx{0};
};

[[nodiscard]] cv::Rect2f to_rect2f(const cv::Rect& r) noexcept {
    return cv::Rect2f(static_cast<float>(r.x),
                      static_cast<float>(r.y),
                      static_cast<float>(r.width),
                      static_cast<float>(r.height));
}

[[nodiscard]] cv::Rect to_rect(const cv::Rect2f& r) noexcept {
    return cv::Rect(static_cast<int>(std::lround(r.x)),
                    static_cast<int>(std::lround(r.y)),
                    static_cast<int>(std::lround(r.width)),
                    static_cast<int>(std::lround(r.height)));
}

template <typename TrackPred>
void greedy_associate(const std::vector<const Detection*>& dets,
                      const std::vector<cv::Rect2f>& det_boxes,
                      float match_thresh,
                      std::vector<bool>& track_matched,
                      std::vector<bool>& det_matched,
                      std::vector<MatchCandidate>& candidates,
                      TrackPred&& is_eligible_track,
                      auto& tracks) {
    candidates.clear();

    for (std::size_t t = 0; t < tracks.size(); ++t) {
        if (track_matched[t] || !is_eligible_track(tracks[t])) {
            continue;
        }
        for (std::size_t d = 0; d < dets.size(); ++d) {
            if (det_matched[d] || tracks[t].class_id != dets[d]->class_id) {
                continue;
            }
            const float iou = ByteTracker::compute_iou(tracks[t].predicted_box, det_boxes[d]);
            if (iou >= match_thresh && iou > 0.0f) {
                candidates.push_back(MatchCandidate{iou, t, d});
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const MatchCandidate& a, const MatchCandidate& b) {
                  return a.iou > b.iou;
              });

    for (const auto& c : candidates) {
        if (track_matched[c.track_idx] || det_matched[c.det_idx]) {
            continue;
        }
        track_matched[c.track_idx] = true;
        det_matched[c.det_idx] = true;

        auto& track = tracks[c.track_idx];
        const Detection& det = *dets[c.det_idx];
        track.kalman.update(det_boxes[c.det_idx]);
        track.confidence = det.confidence;
        track.class_name = det.class_name;
        track.lost_frames = 0;
        track.state = TrackState::Tracked;
    }
}

} // namespace

ByteTracker::ByteTracker(ByteTrackConfig config)
    : config_(config), next_track_id_(1) {}

float ByteTracker::compute_iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width, b.x + b.width);
    const float y2 = std::min(a.y + a.height, b.y + b.height);

    const float inter_w = std::max(0.0f, x2 - x1);
    const float inter_h = std::max(0.0f, y2 - y1);
    const float inter_area = inter_w * inter_h;

    const float area_a = std::max(0.0f, a.width) * std::max(0.0f, a.height);
    const float area_b = std::max(0.0f, b.width) * std::max(0.0f, b.height);
    const float union_area = area_a + area_b - inter_area;
    if (union_area <= 0.0f) {
        return 0.0f;
    }
    return inter_area / union_area;
}

std::vector<TrackedObject> ByteTracker::update(const std::vector<Detection>& detections) {
    // 1. Filter detections by min_box_area and partition into high/low confidence
    std::vector<const Detection*> high_dets;
    std::vector<cv::Rect2f> high_boxes;
    std::vector<const Detection*> low_dets;
    std::vector<cv::Rect2f> low_boxes;
    high_dets.reserve(detections.size());
    high_boxes.reserve(detections.size());

    for (const auto& det : detections) {
        if (det.box.width <= 0 || det.box.height <= 0) {
            continue;
        }
        if (static_cast<float>(det.box.area()) < config_.min_box_area) {
            continue;
        }
        if (det.confidence >= config_.high_thresh) {
            high_dets.push_back(&det);
            high_boxes.push_back(to_rect2f(det.box));
        } else if (det.confidence >= config_.low_thresh) {
            low_dets.push_back(&det);
            low_boxes.push_back(to_rect2f(det.box));
        }
    }

    // 2. Predict current-frame bounding boxes for all Tracked and Lost tracks
    for (auto& track : tracks_) {
        if (track.state == TrackState::Tracked || track.state == TrackState::Lost) {
            track.predicted_box = track.kalman.predict();
        }
    }

    std::vector<bool> track_matched(tracks_.size(), false);
    std::vector<bool> high_matched(high_dets.size(), false);
    std::vector<bool> low_matched(low_dets.size(), false);
    std::vector<MatchCandidate> candidates;

    // 3. Stage 1 Association: high-confidence detections vs Tracked + Lost tracks
    greedy_associate(
        high_dets,
        high_boxes,
        config_.match_thresh,
        track_matched,
        high_matched,
        candidates,
        [](const ByteTrack& t) {
            return t.state == TrackState::Tracked || t.state == TrackState::Lost;
        },
        tracks_);

    // 4. Stage 2 Association: low-confidence detections vs remaining unmatched Tracked tracks
    greedy_associate(
        low_dets,
        low_boxes,
        config_.match_thresh,
        track_matched,
        low_matched,
        candidates,
        [](const ByteTrack& t) {
            return t.state == TrackState::Tracked;
        },
        tracks_);

    // 5. Mark unmatched tracks as Lost and purge tracks exceeding track_buffer
    for (std::size_t t = 0; t < tracks_.size(); ++t) {
        if (!track_matched[t]) {
            tracks_[t].lost_frames++;
            tracks_[t].state = TrackState::Lost;
        }
    }

    std::erase_if(tracks_, [this](const ByteTrack& t) {
        return t.lost_frames > config_.track_buffer;
    });

    // 6. Spawn new Tracked tracks from unmatched high-confidence detections only
    for (std::size_t d = 0; d < high_dets.size(); ++d) {
        if (high_matched[d]) {
            continue;
        }
        const Detection& det = *high_dets[d];
        ByteTrack new_track;
        new_track.track_id = next_track_id_++;
        new_track.class_id = det.class_id;
        new_track.class_name = det.class_name;
        new_track.confidence = det.confidence;
        new_track.state = TrackState::Tracked;
        new_track.lost_frames = 0;
        new_track.kalman = KalmanFilter(config_.kalman_config);
        new_track.kalman.initiate(high_boxes[d]);
        new_track.predicted_box = high_boxes[d];
        tracks_.push_back(std::move(new_track));
    }

    // 7. Build output for Tracked tracks and Lost tracks within max_coast_frames
    std::vector<TrackedObject> output;
    output.reserve(tracks_.size());
    for (const auto& track : tracks_) {
        if (track.state == TrackState::Tracked) {
            TrackedObject obj;
            obj.track_id = track.track_id;
            obj.class_id = track.class_id;
            obj.class_name = track.class_name;
            obj.confidence = track.confidence;
            obj.box = to_rect(track.kalman.get_box());
            obj.lost_frames = 0;
            output.push_back(std::move(obj));
        } else if (track.state == TrackState::Lost &&
                   track.lost_frames <= config_.max_coast_frames) {
            TrackedObject obj;
            obj.track_id = track.track_id;
            obj.class_id = track.class_id;
            obj.class_name = track.class_name;
            obj.confidence = track.confidence;
            obj.box = to_rect(track.predicted_box);
            obj.lost_frames = track.lost_frames;
            output.push_back(std::move(obj));
        }
    }

    return output;
}

void ByteTracker::reset() {
    tracks_.clear();
    next_track_id_ = 1;
}
