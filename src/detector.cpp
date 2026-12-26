#include "../include/detector.hpp"

#include <iostream>
#include <fstream>
#include <stdexcept>
#include <filesystem>
#include <algorithm>
#include <array>
#include <iomanip>

#if defined(EDGESTREAM_HAS_TENSORRT) && defined(EDGESTREAM_HAS_CUDA)
namespace {

class TRTLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << "[TensorRT] " << msg << std::endl;
        }
    }
};

static TRTLogger gTRTLogger;

} // anonymous namespace
#endif

const std::vector<std::string>& Detector::get_coco_labels() {
    static const std::vector<std::string> coco_labels = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
        "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    };
    return coco_labels;
}

std::string Detector::resolve_engine_candidate(const std::string& path) {
    if (path.ends_with(".engine") && std::filesystem::exists(path)) {
        return path;
    }

    std::filesystem::path p(path);
    std::string stem = p.stem().string();
    std::filesystem::path dir = p.parent_path();
    if (dir.empty()) dir = "models";

    std::vector<std::string> candidates = {
        (dir / (stem + ".engine")).string(),
        (dir / (stem + "_f16.engine")).string(),
        (dir / (stem + "_fp16.engine")).string(),
        (dir / (stem + "_sm86_fp16.engine")).string()
    };

    if (stem.find("yolov8n") != std::string::npos) {
        candidates.push_back((dir / "yolov8n_fp16.engine").string());
        candidates.push_back((dir / "yolov8n_sm86_fp16.engine").string());
    } else if (stem.find("yolov8s") != std::string::npos) {
        candidates.push_back((dir / "yolov8s_fp16.engine").string());
    } else if (stem.find("rtdetr-l") != std::string::npos) {
        candidates.push_back((dir / "rtdetr-l_fp16.engine").string());
        candidates.push_back((dir / "rtdetr-l_f16.engine").string());
        candidates.push_back((dir / "rtdetr-l.engine").string());
    }

    for (const auto& cand : candidates) {
        if (std::filesystem::exists(cand)) {
            return cand;
        }
    }

    if (std::filesystem::exists(path)) {
        return path;
    }
    return "";
}

std::string Detector::resolve_onnx_candidate(const std::string& model_path, const std::string& explicit_onnx) {
    if (!explicit_onnx.empty() && std::filesystem::exists(explicit_onnx)) {
        return explicit_onnx;
    }
    if (model_path.ends_with(".onnx") && std::filesystem::exists(model_path)) {
        return model_path;
    }

    std::filesystem::path p(model_path);
    std::string stem = p.stem().string();
    std::filesystem::path dir = p.parent_path();
    if (dir.empty()) dir = "models";

    std::vector<std::string> candidates = {
        (dir / (stem + ".onnx")).string()
    };

    if (stem.find("yolov8n") != std::string::npos) {
        candidates.push_back((dir / "yolov8n.onnx").string());
        candidates.push_back((dir / "yolov8n_f16.onnx").string());
        candidates.push_back((dir / "yolov8n_f32.onnx").string());
        candidates.push_back((dir / "yolov8n_int8.onnx").string());
    } else if (stem.find("yolov8s") != std::string::npos) {
        candidates.push_back((dir / "yolov8s.onnx").string());
    } else if (stem.find("rtdetr-l") != std::string::npos) {
        candidates.push_back((dir / "rtdetr-l.onnx").string());
        candidates.push_back((dir / "rtdetr-l_f16.onnx").string());
        candidates.push_back((dir / "rtdetr-l_f32.onnx").string());
    }

    for (const auto& cand : candidates) {
        if (std::filesystem::exists(cand)) {
            return cand;
        }
    }

    if (std::filesystem::exists(model_path)) {
        return model_path;
    }
    return "";
}

Detector::Detector(const DetectorConfig& config)
    : config_(config), labels_(get_coco_labels()) {

    std::string engine_candidate = resolve_engine_candidate(config_.model_path);
    std::string onnx_candidate = resolve_onnx_candidate(config_.model_path, config_.onnx_path);

    bool allow_engine = (config_.use_cuda && (config_.backend == "AUTO" || config_.backend == "ENGINE"));
    bool allow_onnx_gpu = (config_.use_cuda && (config_.backend == "AUTO" || config_.backend == "CUDA" || config_.backend == "ENGINE"));
    bool allow_onnx_cpu = (config_.backend == "AUTO" || config_.backend == "CPU" || config_.backend == "CUDA" || config_.backend == "ENGINE" || !config_.use_cuda);

    std::cout << "[INFO] Initializing Detector pipeline (fallback: .engine -> ONNX GPU -> ONNX CPU)\n";
    std::cout << "[INFO] Configured Model: " << config_.model_path << " (Backend preference: " << config_.backend << ")\n";

    // Step 1: Attempt Native TensorRT .engine
#if defined(EDGESTREAM_HAS_TENSORRT) && defined(EDGESTREAM_HAS_CUDA)
    if (allow_engine && !engine_candidate.empty()) {
        try {
            if (init_tensorrt(engine_candidate)) {
                std::cout << "[INFO] Inference Backend: TensorRT Native C++ (NVIDIA Tensor Cores)\n";
                std::cout << "[INFO] Loaded Plan:        " << active_model_path_ << "\n";
                return;
            }
        } catch (const std::exception& e) {
            std::cerr << "[WARN] TensorRT engine failed (" << e.what()
                      << "). Falling back to ONNX on GPU (CUDA EP)...\n";
            cleanup_cuda();
        }
    } else if (allow_engine) {
        std::cout << "[INFO] No compatible .engine plan found. Falling back to ONNX on GPU...\n";
    }
#else
    (void)engine_candidate;
    if (allow_engine) {
        std::cout << "[INFO] TensorRT support not compiled in. Falling back to ONNX...\n";
    }
#endif

    // Step 2: Attempt ONNX on GPU via ONNX Runtime CUDA Execution Provider
#ifdef EDGESTREAM_HAS_CUDA
    if (allow_onnx_gpu && !onnx_candidate.empty()) {
        try {
            if (init_onnx_cuda(onnx_candidate)) {
                const auto file_size_mb = std::filesystem::file_size(active_model_path_) / (1024.0 * 1024.0);
                std::cout << "[INFO] Inference Backend: ONNX Runtime CUDA Execution Provider ("
                          << (is_fp16_model_ ? "FP16 Half-Precision" : "FP32 Single-Precision") << ")\n";
                std::cout << "[INFO] Loaded Model:      " << active_model_path_
                          << " (" << std::fixed << std::setprecision(1) << file_size_mb << " MB)\n";
                return;
            }
        } catch (const std::exception& e) {
            std::cerr << "[WARN] ONNX Runtime CUDA EP failed (" << e.what()
                      << "). Falling back to ONNX on CPU...\n";
        }
    } else if (allow_onnx_gpu) {
        std::cout << "[INFO] No compatible ONNX model found for GPU. Falling back to CPU...\n";
    }
#else
    if (allow_onnx_gpu) {
        std::cout << "[INFO] CUDA support not compiled in. Falling back to CPU...\n";
    }
#endif

    // Step 3: Attempt ONNX on CPU (OpenCV DNN / ONNX Runtime CPU)
    if (allow_onnx_cpu && !onnx_candidate.empty()) {
        try {
            if (init_onnx_cpu(onnx_candidate)) {
                std::cout << "[INFO] Inference Backend: CPU Fallback ("
                          << (ort_session_ ? "ONNX Runtime CPU" : "OpenCV DNN CPU") << ")\n";
                std::cout << "[INFO] Loaded Model:      " << active_model_path_ << "\n";
                return;
            }
        } catch (const std::exception& e) {
            std::cerr << "[ERROR] ONNX CPU initialization failed: " << e.what() << "\n";
        }
    }

    throw std::runtime_error("Detector Error: All execution backends (.engine -> ONNX GPU -> ONNX CPU) failed to initialize for model path: " + config_.model_path);
}

Detector::~Detector() {
#if defined(EDGESTREAM_HAS_TENSORRT) && defined(EDGESTREAM_HAS_CUDA)
    cleanup_cuda();
#endif
}

#if defined(EDGESTREAM_HAS_TENSORRT) && defined(EDGESTREAM_HAS_CUDA)
void Detector::cleanup_cuda() {
    if (d_input_) {
        cudaFree(d_input_);
        d_input_ = nullptr;
    }
    if (d_output_) {
        cudaFree(d_output_);
        d_output_ = nullptr;
    }
    if (cuda_stream_) {
        cudaStreamDestroy(cuda_stream_);
        cuda_stream_ = nullptr;
    }
    trt_context_.reset();
    trt_engine_.reset();
    trt_runtime_.reset();
}

bool Detector::init_tensorrt(const std::string& engine_path) {
    if (!std::filesystem::exists(engine_path)) {
        return false;
    }

    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) return false;

    std::streamsize engine_size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> engine_data(engine_size);
    if (!file.read(engine_data.data(), engine_size)) {
        return false;
    }

    trt_runtime_.reset(nvinfer1::createInferRuntime(gTRTLogger));
    if (!trt_runtime_) return false;

    trt_engine_.reset(trt_runtime_->deserializeCudaEngine(engine_data.data(), engine_size));
    if (!trt_engine_) return false;

    trt_context_.reset(trt_engine_->createExecutionContext());
    if (!trt_context_) return false;

    // Detect IO tensor names dynamically
    for (int i = 0; i < trt_engine_->getNbIOTensors(); ++i) {
        const char* name = trt_engine_->getIOTensorName(i);
        auto mode = trt_engine_->getTensorIOMode(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            trt_input_name_ = name;
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            trt_output_name_ = name;
        }
    }

    trt_input_elements_ = 1 * 3 * config_.input_height * config_.input_width;
    auto out_dims = trt_engine_->getTensorShape(trt_output_name_.c_str());
    if (out_dims.nbDims >= 3 && out_dims.d[1] > 0 && out_dims.d[2] > 0) {
        trt_output_dim1_ = static_cast<int>(out_dims.d[1]);
        trt_output_dim2_ = static_cast<int>(out_dims.d[2]);
    } else {
        trt_output_dim1_ = is_rtdetr(300, 84) ? 300 : 84;
        trt_output_dim2_ = is_rtdetr(300, 84) ? 84 : 8400;
    }
    trt_output_elements_ = static_cast<size_t>(trt_output_dim1_) * static_cast<size_t>(trt_output_dim2_);

    cudaError_t err_in = cudaMalloc(&d_input_, trt_input_elements_ * sizeof(float));
    cudaError_t err_out = cudaMalloc(&d_output_, trt_output_elements_ * sizeof(float));
    cudaError_t err_str = cudaStreamCreate(&cuda_stream_);

    if (err_in != cudaSuccess || err_out != cudaSuccess || err_str != cudaSuccess) {
        cleanup_cuda();
        return false;
    }

    trt_context_->setInputTensorAddress(trt_input_name_.c_str(), d_input_);
    trt_context_->setOutputTensorAddress(trt_output_name_.c_str(), d_output_);

    trt_host_output_.resize(trt_output_elements_);
    active_backend_ = BackendType::TENSORRT_ENGINE;
    active_model_path_ = engine_path;
    return true;
}
#endif

#ifdef EDGESTREAM_HAS_CUDA
bool Detector::init_onnx_cuda(const std::string& onnx_path) {
    if (!std::filesystem::exists(onnx_path)) return false;

    OrtCUDAProviderOptions cuda_options{};
    cuda_options.device_id = 0;
    session_options_ = Ort::SessionOptions();
    session_options_.AppendExecutionProvider_CUDA(cuda_options);
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    ort_session_ = std::make_unique<Ort::Session>(env_, onnx_path.c_str(), session_options_);

    auto type_info = ort_session_->GetInputTypeInfo(0);
    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    is_fp16_model_ = (tensor_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);

    Ort::AllocatorWithDefaultOptions allocator;
    ort_input_name_ = ort_session_->GetInputNameAllocated(0, allocator).get();
    ort_output_name_ = ort_session_->GetOutputNameAllocated(0, allocator).get();

    active_backend_ = BackendType::ONNX_CUDA;
    active_model_path_ = onnx_path;
    return true;
}
#endif

bool Detector::init_onnx_cpu(const std::string& onnx_path) {
    if (!std::filesystem::exists(onnx_path)) return false;

    // Try OpenCV DNN first (fast and lightweight on CPU)
    try {
        net_ = cv::dnn::readNetFromONNX(onnx_path);
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        active_backend_ = BackendType::ONNX_CPU;
        active_model_path_ = onnx_path;
        return true;
    } catch (...) {
        // OpenCV DNN can fail on FP16 weights. Fall back to ONNX Runtime CPU.
    }

    try {
        session_options_ = Ort::SessionOptions();
        session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        ort_session_ = std::make_unique<Ort::Session>(env_, onnx_path.c_str(), session_options_);

        auto type_info = ort_session_->GetInputTypeInfo(0);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        is_fp16_model_ = (tensor_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);

        Ort::AllocatorWithDefaultOptions allocator;
        ort_input_name_ = ort_session_->GetInputNameAllocated(0, allocator).get();
        ort_output_name_ = ort_session_->GetOutputNameAllocated(0, allocator).get();

        active_backend_ = BackendType::ONNX_CPU;
        active_model_path_ = onnx_path;
        return true;
    } catch (...) {
        return false;
    }
}

std::string Detector::get_backend_name() const {
    switch (active_backend_) {
        case BackendType::TENSORRT_ENGINE:
            return "TensorRT (.engine)";
        case BackendType::ONNX_CUDA:
            return "ONNX Runtime (CUDA)";
        case BackendType::ONNX_CPU:
            return ort_session_ ? "ONNX Runtime (CPU)" : "OpenCV DNN (CPU)";
    }
    return "Unknown";
}

bool Detector::is_rtdetr(int dim1, int dim2) const noexcept {
    if (config_.architecture == "RTDETR") return true;
    if (config_.architecture == "YOLO") return false;
    if (active_model_path_.find("rtdetr") != std::string::npos ||
        config_.model_path.find("rtdetr") != std::string::npos) {
        return true;
    }
    // RT-DETR outputs [1, 300, 84] (queries x (4 + classes)) whereas YOLOv8 outputs [1, 84, 8400]
    return (dim1 == 300 && dim2 < 300);
}

cv::Mat Detector::format_output_matrix(float* raw_data, int dim1, int dim2) const {
    cv::Mat raw_mat(dim1, dim2, CV_32F, raw_data);
    if (is_rtdetr(dim1, dim2)) {
        return raw_mat.clone();
    }
    return raw_mat.t();
}

std::vector<Detection> Detector::detect(const cv::Mat& frame) {
    if (frame.empty()) return {};

    cv::Mat blob;
    cv::dnn::blobFromImage(frame, blob, 1.0 / 255.0,
                           cv::Size(config_.input_width, config_.input_height),
                           cv::Scalar(), true, false);

    cv::Mat detections;
    bool rtdetr_mode = false;

#if defined(EDGESTREAM_HAS_TENSORRT) && defined(EDGESTREAM_HAS_CUDA)
    if (active_backend_ == BackendType::TENSORRT_ENGINE && trt_context_) {
        // 1. Native TensorRT C++ Forward Pass
        cudaMemcpyAsync(d_input_, blob.ptr<float>(), trt_input_elements_ * sizeof(float),
                        cudaMemcpyHostToDevice, cuda_stream_);

        trt_context_->enqueueV3(cuda_stream_);

        cudaMemcpyAsync(trt_host_output_.data(), d_output_, trt_output_elements_ * sizeof(float),
                        cudaMemcpyDeviceToHost, cuda_stream_);
        cudaStreamSynchronize(cuda_stream_);

        rtdetr_mode = is_rtdetr(trt_output_dim1_, trt_output_dim2_);
        detections = format_output_matrix(trt_host_output_.data(), trt_output_dim1_, trt_output_dim2_);

    } else
#endif
    if (ort_session_) {
        // 2. ONNX Runtime Forward Pass (CUDA EP or CPU)
        std::array<int64_t, 4> input_shape = {1, 3, config_.input_height, config_.input_width};
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        Ort::Value input_tensor{nullptr};
        std::vector<Ort::Float16_t> fp16_input;
        const size_t total_elements = 1 * 3 * config_.input_height * config_.input_width;

        if (is_fp16_model_) {
            const float* src = blob.ptr<float>();
            fp16_input.resize(total_elements);
            for (size_t i = 0; i < total_elements; ++i) {
                fp16_input[i] = Ort::Float16_t(src[i]);
            }
            input_tensor = Ort::Value::CreateTensor<Ort::Float16_t>(
                memory_info,
                fp16_input.data(),
                total_elements,
                input_shape.data(),
                input_shape.size()
            );
        } else {
            input_tensor = Ort::Value::CreateTensor<float>(
                memory_info,
                blob.ptr<float>(),
                total_elements,
                input_shape.data(),
                input_shape.size()
            );
        }

        const char* input_names[] = {ort_input_name_.c_str()};
        const char* output_names[] = {ort_output_name_.c_str()};

        auto output_tensors = ort_session_->Run(
            Ort::RunOptions{nullptr},
            input_names, &input_tensor, 1,
            output_names, 1
        );

        auto out_type_info = output_tensors[0].GetTensorTypeAndShapeInfo();
        auto out_shape = out_type_info.GetShape();
        int dim1 = (out_shape.size() >= 3 && out_shape[1] > 0) ? static_cast<int>(out_shape[1]) : 84;
        int dim2 = (out_shape.size() >= 3 && out_shape[2] > 0) ? static_cast<int>(out_shape[2]) : 8400;

        std::vector<float> fp32_output;
        float* raw_output = nullptr;

        if (out_type_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            size_t out_elements = out_type_info.GetElementCount();
            fp32_output.resize(out_elements);
            const auto* half_out = output_tensors[0].GetTensorData<Ort::Float16_t>();
            for (size_t i = 0; i < out_elements; ++i) {
                fp32_output[i] = static_cast<float>(half_out[i]);
            }
            raw_output = fp32_output.data();
        } else {
            raw_output = output_tensors[0].GetTensorMutableData<float>();
        }

        rtdetr_mode = is_rtdetr(dim1, dim2);
        detections = format_output_matrix(raw_output, dim1, dim2);

    } else {
        // 3. OpenCV DNN CPU Forward Pass
        net_.setInput(blob);
        std::vector<cv::Mat> outputs;
        net_.forward(outputs, net_.getUnconnectedOutLayersNames());
        cv::Mat output_data = outputs[0];
        int dim1 = output_data.size[1];
        int dim2 = output_data.size[2];
        rtdetr_mode = is_rtdetr(dim1, dim2);
        detections = format_output_matrix(output_data.ptr<float>(), dim1, dim2);
    }

    return postprocess(detections, frame.size(), rtdetr_mode);
}

std::vector<Detection> Detector::postprocess(const cv::Mat& detections, const cv::Size& orig_size, bool rtdetr_mode) {
    const int rows = detections.rows;       // 8400 (YOLO) or 300 (RT-DETR)
    const int dimensions = detections.cols; // 84 (4 bbox + 80 classes)

    const float x_factor = rtdetr_mode
                               ? static_cast<float>(orig_size.width)
                               : static_cast<float>(orig_size.width) / static_cast<float>(config_.input_width);
    const float y_factor = rtdetr_mode
                               ? static_cast<float>(orig_size.height)
                               : static_cast<float>(orig_size.height) / static_cast<float>(config_.input_height);

    std::vector<int> class_ids;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;

    for (int i = 0; i < rows; ++i) {
        const float* row_ptr = detections.ptr<float>(i);
        const float* scores = row_ptr + 4;

        cv::Mat scores_mat(1, dimensions - 4, CV_32F, const_cast<float*>(scores));
        cv::Point class_id_point;
        double max_class_score = 0.0;
        cv::minMaxLoc(scores_mat, nullptr, &max_class_score, nullptr, &class_id_point);

        if (max_class_score > config_.confidence_threshold) {
            float cx = row_ptr[0];
            float cy = row_ptr[1];
            float w  = row_ptr[2];
            float h  = row_ptr[3];

            int left   = static_cast<int>((cx - 0.5f * w) * x_factor);
            int top    = static_cast<int>((cy - 0.5f * h) * y_factor);
            int width  = static_cast<int>(w * x_factor);
            int height = static_cast<int>(h * y_factor);

            left   = std::max(0, left);
            top    = std::max(0, top);
            width  = std::min(width, orig_size.width - left);
            height = std::min(height, orig_size.height - top);

            if (width > 0 && height > 0) {
                confidences.push_back(static_cast<float>(max_class_score));
                class_ids.push_back(class_id_point.x);
                boxes.emplace_back(left, top, width, height);
            }
        }
    }

    if (rtdetr_mode) {
        // RT-DETR is NMS-free (set-predicted queries); filter directly by score_threshold
        std::vector<Detection> results;
        results.reserve(boxes.size());
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (confidences[i] < config_.score_threshold) continue;
            Detection det;
            det.class_id = class_ids[i];
            det.class_name = (det.class_id >= 0 && det.class_id < static_cast<int>(labels_.size()))
                                 ? labels_[det.class_id] : "unknown";
            det.confidence = confidences[i];
            det.box = boxes[i];
            results.push_back(std::move(det));
        }
        return results;
    }

    std::vector<int> nms_indices;
    cv::dnn::NMSBoxes(boxes, confidences, config_.score_threshold, config_.nms_threshold, nms_indices);

    std::vector<Detection> results;
    results.reserve(nms_indices.size());

    for (int idx : nms_indices) {
        Detection det;
        det.class_id = class_ids[idx];
        det.class_name = (det.class_id >= 0 && det.class_id < static_cast<int>(labels_.size()))
                             ? labels_[det.class_id] : "unknown";
        det.confidence = confidences[idx];
        det.box = boxes[idx];
        results.push_back(std::move(det));
    }

    return results;
}
