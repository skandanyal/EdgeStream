#include "../include/kalmanFilter.hpp"
#include <algorithm>
#include <cmath>

namespace {

constexpr float kMinAspectRatio = 1e-3f;
constexpr float kMinHeight = 1e-3f;

[[nodiscard]] bool is_valid_bbox(const cv::Rect2f& bbox) noexcept {
    return std::isfinite(bbox.x) && std::isfinite(bbox.y) &&
           std::isfinite(bbox.width) && std::isfinite(bbox.height) &&
           bbox.width > 0.0f && bbox.height > 0.0f;
}

} // namespace

KalmanFilter::KalmanFilter(KalmanConfig config) : config_(config) {
    // Constant-velocity transition matrix F (dt = 1)
    F_(0, 4) = 1.0f;
    F_(1, 5) = 1.0f;
    F_(2, 6) = 1.0f;
    F_(3, 7) = 1.0f;

    // Measurement matrix H observes [cx, cy, a, h]
    H_(0, 0) = 1.0f;
    H_(1, 1) = 1.0f;
    H_(2, 2) = 1.0f;
    H_(3, 3) = 1.0f;
}

void KalmanFilter::initiate(const cv::Rect2f& bbox) {
    if (!is_valid_bbox(bbox)) {
        return;
    }

    const float cx = bbox.x + 0.5f * bbox.width;
    const float cy = bbox.y + 0.5f * bbox.height;
    const float h = bbox.height;
    const float a = bbox.width / h;

    x_ = cv::Matx<float, 8, 1>::zeros();
    x_(0) = cx;
    x_(1) = cy;
    x_(2) = a;
    x_(3) = h;

    const float pos_std = 2.0f * config_.std_weight_position * h;
    const float vel_std = 10.0f * config_.std_weight_velocity * h;
    constexpr float kInitAspectPosStd = 1e-2f;
    constexpr float kInitAspectVelStd = 1e-5f;

    P_ = cv::Matx<float, 8, 8>::zeros();
    P_(0, 0) = pos_std * pos_std;
    P_(1, 1) = pos_std * pos_std;
    P_(2, 2) = kInitAspectPosStd * kInitAspectPosStd;
    P_(3, 3) = pos_std * pos_std;
    P_(4, 4) = vel_std * vel_std;
    P_(5, 5) = vel_std * vel_std;
    P_(6, 6) = kInitAspectVelStd * kInitAspectVelStd;
    P_(7, 7) = vel_std * vel_std;

    initialized_ = true;
}

cv::Rect2f KalmanFilter::predict() {
    if (!initialized_) {
        return cv::Rect2f{};
    }

    // Zero vertical velocity if predicted height would become non-positive (SORT/ByteTrack convention)
    if (x_(3) <= 0.0f || (x_(3) + x_(7)) <= 0.0f) {
        x_(4) = 0.0f;
        x_(5) = 0.0f;
        x_(6) = 0.0f;
        x_(7) = 0.0f;
    }

    const float h_safe = std::max(x_(3), 1.0f);
    const float pos_std = config_.std_weight_position * h_safe;
    const float vel_std = config_.std_weight_velocity * h_safe;
    constexpr float kAspectPosStd = 1e-2f;
    constexpr float kAspectVelStd = 1e-5f;

    cv::Matx<float, 8, 8> Q = cv::Matx<float, 8, 8>::zeros();
    Q(0, 0) = pos_std * pos_std;
    Q(1, 1) = pos_std * pos_std;
    Q(2, 2) = kAspectPosStd * kAspectPosStd;
    Q(3, 3) = pos_std * pos_std;
    Q(4, 4) = vel_std * vel_std;
    Q(5, 5) = vel_std * vel_std;
    Q(6, 6) = kAspectVelStd * kAspectVelStd;
    Q(7, 7) = vel_std * vel_std;

    x_ = F_ * x_;
    P_ = F_ * P_ * F_.t() + Q;

    if (x_(3) <= 0.0f) {
        x_(3) = kMinHeight;
        x_(4) = 0.0f;
        x_(5) = 0.0f;
        x_(6) = 0.0f;
        x_(7) = 0.0f;
    }
    if (x_(2) <= 0.0f) {
        x_(2) = kMinAspectRatio;
        x_(6) = 0.0f;
    }

    return state_to_rect();
}

void KalmanFilter::update(const cv::Rect2f& bbox) {
    if (!is_valid_bbox(bbox)) {
        return;
    }
    if (!initialized_) {
        initiate(bbox);
        return;
    }

    const float cx = bbox.x + 0.5f * bbox.width;
    const float cy = bbox.y + 0.5f * bbox.height;
    const float h_meas = bbox.height;
    const float a_meas = bbox.width / h_meas;

    const cv::Matx<float, 4, 1> z(cx, cy, a_meas, h_meas);
    const cv::Matx<float, 4, 1> y = z - H_ * x_;

    const float h_safe = std::max(x_(3), 1.0f);
    const float pos_std = config_.std_weight_position * h_safe;
    constexpr float kMeasAspectStd = 1e-1f;

    cv::Matx<float, 4, 4> R = cv::Matx<float, 4, 4>::zeros();
    R(0, 0) = pos_std * pos_std;
    R(1, 1) = pos_std * pos_std;
    R(2, 2) = kMeasAspectStd * kMeasAspectStd;
    R(3, 3) = pos_std * pos_std;

    const cv::Matx<float, 8, 4> PHt = P_ * H_.t();
    const cv::Matx<float, 4, 4> S = H_ * PHt + R;

    cv::Matx<float, 4, 8> Kt;
    if (!cv::solve(S, H_ * P_, Kt, cv::DECOMP_CHOLESKY)) {
        cv::solve(S, H_ * P_, Kt, cv::DECOMP_SVD);
    }
    const cv::Matx<float, 8, 4> K = Kt.t();

    x_ = x_ + K * y;

    // Joseph form preserves symmetry and positive semi-definiteness
    const cv::Matx<float, 8, 8> I_KH = cv::Matx<float, 8, 8>::eye() - K * H_;
    P_ = I_KH * P_ * I_KH.t() + K * R * K.t();

    if (x_(3) <= 0.0f) {
        x_(3) = kMinHeight;
        x_(7) = 0.0f;
    }
    if (x_(2) <= 0.0f) {
        x_(2) = kMinAspectRatio;
        x_(6) = 0.0f;
    }
}

cv::Rect2f KalmanFilter::get_box() const {
    if (!initialized_) {
        return cv::Rect2f{};
    }
    return state_to_rect();
}

bool KalmanFilter::is_initialized() const noexcept {
    return initialized_;
}

cv::Rect2f KalmanFilter::state_to_rect() const {
    const float h = std::max(x_(3), kMinHeight);
    const float a = std::max(x_(2), kMinAspectRatio);
    const float w = std::max(a * h, kMinHeight);
    const float cx = x_(0);
    const float cy = x_(1);
    return cv::Rect2f(cx - 0.5f * w, cy - 0.5f * h, w, h);
}
