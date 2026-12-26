#pragma once

#include <opencv2/core.hpp>

/**
 * @brief Process and measurement noise weight parameters for the 8-state bounding-box Kalman filter.
 */
struct KalmanConfig {
    float std_weight_position{0.05f};
    float std_weight_velocity{0.00625f};
};

/**
 * @brief Standard 8-state constant-velocity bounding-box Kalman filter.
 *
 * State vector: [cx, cy, a, h, vx, vy, va, vh]^T where (cx, cy) is the box center,
 * a = w / h is the aspect ratio, and h is the height.
 */
class KalmanFilter {
public:
    /**
     * @brief Construct a new KalmanFilter with the given noise configuration.
     */
    explicit KalmanFilter(KalmanConfig config = KalmanConfig{});
    ~KalmanFilter() = default;

    /**
     * @brief Initialize filter state and covariance from an initial bounding box.
     * @param bbox Initial bounding box; ignored if width <= 0 or height <= 0.
     */
    void initiate(const cv::Rect2f& bbox);

    /**
     * @brief Advance the state by one time step using the constant-velocity model.
     * @return Predicted bounding box with positive width and height, or empty rect if uninitialized.
     */
    cv::Rect2f predict();

    /**
     * @brief Correct the state estimate with a new observed bounding box measurement.
     * @param bbox Observed bounding box; ignored if width <= 0 or height <= 0.
     */
    void update(const cv::Rect2f& bbox);

    /**
     * @brief Return the current estimated bounding box.
     */
    [[nodiscard]] cv::Rect2f get_box() const;

    /**
     * @brief Check whether the filter has been initialized with a valid bounding box.
     */
    [[nodiscard]] bool is_initialized() const noexcept;

private:
    [[nodiscard]] cv::Rect2f state_to_rect() const;

    KalmanConfig config_;
    bool initialized_{false};

    cv::Matx<float, 8, 1> x_{cv::Matx<float, 8, 1>::zeros()};
    cv::Matx<float, 8, 8> P_{cv::Matx<float, 8, 8>::eye()};
    cv::Matx<float, 8, 8> F_{cv::Matx<float, 8, 8>::eye()};
    cv::Matx<float, 4, 8> H_{cv::Matx<float, 4, 8>::zeros()};
};
