FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-venv \
    python3.10-dev \
    python3.10-distutils \
    python3-pip \
    build-essential \
    gdb \
    g++ \
    ffmpeg \
    nano \
    awscli \
    wget \
    curl \
    git \
    openssl \
    libssl-dev \
    unzip \
    vim \
    tmux \
    sox \
    libsox-fmt-all \
    libsox-fmt-mp3 \
    libsndfile1-dev \
    librdmacm1 \
    libibumad3 \
    librdmacm-dev \
    libibverbs1 \
    libibverbs-dev \
    ibverbs-utils \
    ibverbs-providers \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Set Python symlinks
RUN ln -sf /usr/bin/python3.10 /usr/bin/python3 && \
    ln -sf /usr/bin/python3.10 /usr/bin/python

WORKDIR /app

# Install core Python deps
RUN pip install --no-cache-dir --upgrade pip setuptools wheel kafka_python openai-whisper

RUN curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip" \
    && unzip awscliv2.zip \
    && ./aws/install \
    && rm -rf awscliv2.zip ./aws

# 🔹 Install OpenTelemetry packages WITH logging support
RUN pip install --no-cache-dir \
    kafka-python \
    protobuf \
    opentelemetry-api>=1.20.0 \
    opentelemetry-sdk>=1.20.0 \
    opentelemetry-exporter-otlp>=1.20.0 \
    opentelemetry-exporter-otlp-proto-grpc>=1.20.0 \
    opentelemetry-exporter-otlp-proto-http>=1.20.0 \
    opentelemetry-instrumentation>=0.41b0 \
    opentelemetry-instrumentation-kafka-python>=0.41b0 \
    opentelemetry-instrumentation-logging>=0.41b0 \
    opentelemetry-propagator-b3>=1.20.0 \
    opentelemetry-propagator-jaeger>=1.20.0 \
    opentelemetry-propagator-aws-xray

# Copy project
COPY . .

# Install your project in editable mode
RUN pip install -e .

RUN pip cache purge

WORKDIR /app/src/f5_tts

# 🔹 Enhanced environment variables for logging
ENV OTEL_EXPORTER_ENDPOINT="http://alloy.alloy.svc.cluster.local:4318"
ENV OTEL_SERVICE_NAME="f5-tts-consumer"
ENV OTEL_RESOURCE_ATTRIBUTES="service.name=f5-tts-consumer,service.version=1.0.0"
ENV OTEL_LOG_LEVEL="info"
ENV OTEL_LOGS_EXPORTER="otlp"
ENV OTEL_TRACES_EXPORTER="otlp"
ENV OTEL_METRICS_EXPORTER="otlp"

# 🔹 Use opentelemetry-instrument with logging enabled
CMD ["opentelemetry-instrument", \
     "--traces_exporter", "otlp", \
     "--metrics_exporter", "otlp", \
     "--logs_exporter", "otlp", \
     "--service_name", "f5-tts-consumer", \
     "python", "-m", "kafka_utils.kafka_consumer_utils"]