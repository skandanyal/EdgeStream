# =========================================================================
# Stage 1: Build Environment
# =========================================================================
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ARG ORT_VERSION=1.20.1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    pkg-config \
    libopencv-dev \
    libsqlite3-dev \
    libyaml-cpp-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Fetch ONNX Runtime C++ SDK so builds succeed from a fresh git clone
RUN mkdir -p /opt/onnxruntime && \
    curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz" \
      -o /tmp/onnxruntime.tgz && \
    tar -xzf /tmp/onnxruntime.tgz --strip-components=1 -C /opt/onnxruntime && \
    rm -f /tmp/onnxruntime.tgz

WORKDIR /app
COPY . .

RUN cmake -B build \
          -DCMAKE_BUILD_TYPE=Release \
          -DORT_ROOT=/opt/onnxruntime \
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

# Copy stripped binary, ONNX Runtime shared libraries, and runtime configs
COPY --from=builder /app/build/main /app/EdgeStream
COPY --from=builder /opt/onnxruntime/lib /opt/onnxruntime/lib
COPY --from=builder /app/config.yaml /app/config.yaml
COPY --from=builder /app/assets /app/assets
COPY --from=builder /app/models /app/models

# Set library search paths for ONNX Runtime and optional host CUDA libraries
ENV LD_LIBRARY_PATH=/opt/onnxruntime/lib:/usr/local/cuda/lib64

RUN mkdir -p /app/database
VOLUME ["/app/models", "/app/database"]

ENTRYPOINT ["/app/EdgeStream"]
CMD ["assets/traffic2_30fps.mp4", "--headless"]
