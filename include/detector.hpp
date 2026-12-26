#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <onnxruntime_cxx_api.h>
#ifdef EDGESTREAM_HAS_TENSORRT
#include <NvInfer.h>
#endif
#ifdef EDGESTREAM_HAS_CUDA
#include <cuda_runtime_api.h>
#endif
#include <memory>
#include <string>
#include <vector>

struct Detection {
    int class_id{0};
    std::string class_name{};
    float confidence{0.0f};
    cv::Rect box{}; // [left, top, width, height] in original image coordinates
};

enum class BackendType {
    TENSORRT_ENGINE,
    ONNX_CUDA,
    ONNX_CPU
};

struct DetectorConfig {
    std::string model_path{"models/yolov8n_fp16.engine"};
    std::string onnx_path{""}; // Optional explicit fallback ONNX path
    std::string architecture{"AUTO"}; // "AUTO", "YOLO", "RTDETR"
    int input_width{640};
    int input_height{640};
    float score_threshold{0.30f};
    float nms_threshold{0.45f};
    float confidence_threshold{0.30f};
    bool use_cuda{true};
    std::string backend{"AUTO"}; // "AUTO", "ENGINE", "CUDA", "CPU"
};

#ifdef EDGESTREAM_HAS_TENSORRT
struct TRTDeleter {
    template <typename T>
    void operator()(T* obj) const {
        if (obj) delete obj;
    }
};
#endif

class Detector {
public:
    explicit Detector(const DetectorConfig& config);
    ~Detector();

    // Disable copy/move to guarantee strict ownership of GPU allocations
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;
    Detector(Detector&&) = delete;
    Detector& operator=(Detector&&) = delete;

    [[nodiscard]] std::vector<Detection> detect(const cv::Mat& frame);
    [[nodiscard]] std::string get_backend_name() const;
    [[nodiscard]] BackendType get_active_backend() const noexcept { return active_backend_; }
    [[nodiscard]] const std::string& get_active_model_path() const noexcept { return active_model_path_; }
    static const std::vector<std::string>& get_coco_labels();

private:
    static std::string resolve_engine_candidate(const std::string& path);
    static std::string resolve_onnx_candidate(const std::string& model_path, const std::string& explicit_onnx);

#if defined(EDGESTREAM_HAS_TENSORRT) && defined(EDGESTREAM_HAS_CUDA)
    bool init_tensorrt(const std::string& engine_path);
    void cleanup_cuda();
#endif
#ifdef EDGESTREAM_HAS_CUDA
    bool init_onnx_cuda(const std::string& onnx_path);
#endif
    bool init_onnx_cpu(const std::string& onnx_path);

    [[nodiscard]] bool is_rtdetr(int dim1, int dim2) const noexcept;
    [[nodiscard]] cv::Mat format_output_matrix(float* raw_data, int dim1, int dim2) const;
    std::vector<Detection> postprocess(const cv::Mat& detections, const cv::Size& orig_size, bool rtdetr_mode);

    DetectorConfig config_;
    BackendType active_backend_{BackendType::ONNX_CPU};
    std::string active_model_path_{};
    std::vector<std::string> labels_;

#if defined(EDGESTREAM_HAS_TENSORRT) && defined(EDGESTREAM_HAS_CUDA)
    // TensorRT resources
    void* d_input_{nullptr};
    void* d_output_{nullptr};
    cudaStream_t cuda_stream_{nullptr};
    std::string trt_input_name_{"images"};
    std::string trt_output_name_{"output0"};
    size_t trt_input_elements_{0};
    size_t trt_output_elements_{0};
    int trt_output_dim1_{84};
    int trt_output_dim2_{8400};
    std::vector<float> trt_host_output_;
    std::unique_ptr<nvinfer1::IRuntime, TRTDeleter> trt_runtime_{nullptr};
    std::unique_ptr<nvinfer1::ICudaEngine, TRTDeleter> trt_engine_{nullptr};
    std::unique_ptr<nvinfer1::IExecutionContext, TRTDeleter> trt_context_{nullptr};
#endif

    // ONNX Runtime resources
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "EdgeStream_Detector"};
    Ort::SessionOptions session_options_;
    std::unique_ptr<Ort::Session> ort_session_{nullptr};
    std::string ort_input_name_{"images"};
    std::string ort_output_name_{"output0"};
    bool is_fp16_model_{false};

    // OpenCV DNN CPU fallback
    cv::dnn::Net net_;
};
