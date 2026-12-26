# =========================================================================
# Stage 1: Build Environment
# =========================================================================
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    pkg-config \
    libopencv-dev \
    libsqlite3-dev \
    libyaml-cpp-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN cmake -B build \
          -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" \
          -DBUILD_TESTING=OFF && \
    cmake --build build --config Release -j$(nproc) --target main

RUN strip /app/build/main

# =========================================================================
# Stage 2: Production Edge Runtime Image
# =========================================================================
FROM ubuntu:24.04 AS runner

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    libopencv-core406t64 \
    libopencv-imgproc406t64 \
    libopencv-videoio406t64 \
    libopencv-highgui406t64 \
    libopencv-imgcodecs406t64 \
    libopencv-dnn406t64 \
    libsqlite3-0 \
    libyaml-cpp0.8 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy stripped binary and runtime configurations
COPY --from=builder /app/build/main /app/EdgeStream
COPY --from=builder /app/config.yaml /app/config.yaml
COPY --from=builder /app/assets /app/assets
COPY --from=builder /app/models /app/models
COPY --from=builder /app/onnxruntime /app/onnxruntime

# Set library search paths for ONNX Runtime shared objects
ENV LD_LIBRARY_PATH=/app/onnxruntime/onnxruntime-linux-x64-gpu_cuda13-1.31.1/lib:/usr/local/cuda/lib64

RUN mkdir -p /app/database
VOLUME ["/app/database"]

ENTRYPOINT ["/app/EdgeStream"]
CMD ["assets/traffic2_30fps.mp4"]
