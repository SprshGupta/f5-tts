# F5-TTS Voice Service (Hindi / English)

A production wrapper around **F5-TTS**, a flow-matching zero-shot TTS model. It adds a **Kafka-driven TTS microservice** with OpenTelemetry tracing, a TCP streaming server, a Streamlit demo, batch generation to S3, and tooling for fine-tuning on Hindi–English data.

![Python](https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white) ![Kafka](https://img.shields.io/badge/Kafka-consumer%2Fproducer-231F20?logo=apachekafka&logoColor=white) ![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-OTLP-425CC7) ![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Directory Structure](#directory-structure)
- [File Reference](#file-reference)
- [Getting Started](#getting-started)
- [How to Run](#how-to-run)
- [Usage / Message Contract](#usage--message-contract)
- [Configuration](#configuration)
- [Deployment](#deployment)
- [Troubleshooting / Notes](#troubleshooting--notes)
- [Credits & License](#credits--license)

---

## Overview

[F5-TTS](https://github.com/SWivid/F5-TTS) clones a voice from a short reference clip and its transcript. This repository packages it as a **backend service**:

- **Kafka TTS worker.** It consumes protobuf `ServiceRequestEvent`s that carry text, reference audio and the model choice. It runs inference, saves or uploads the audio, then publishes a `ServiceResponseEvent` that contains the audio location and status. Every step is traced with **OpenTelemetry** and exported over OTLP.
- **Streaming socket server.** It returns audio chunks over a TCP socket for low-latency use.
- **Fine-tuning workflow.** This covers dataset preparation, `finetune_cli.py`, and checkpoint tools such as vocab extension and checkpoint shrinking, for training on custom **Hindi–English** data.
- **Tools for quick testing:**
  - a Streamlit UI (`a.py`)
  - a batch generator that reads an Excel sheet and uploads the results to S3 (`test.py`)

## Key Features

- **Zero-shot voice cloning** with F5-TTS / E2-TTS (DiT and UNet-T backbones) and the Vocos vocoder.
- **Kafka microservice:**
  - SASL/SCRAM + SSL connection
  - protobuf request and response events
  - the offset is committed only after a successful publish
  - separate **test** and **prod** topic and group configs
- **Observability.** OpenTelemetry traces, metrics and logs; spans carry Kafka topic and processing-time attributes; it runs through `opentelemetry-instrument`.
- **Model and reference-audio caching** in `kafka_inf.py`. The model and vocoder are loaded once, and preprocessed reference clips are cached.
- **Socket streaming server** (`socket_server.py`) on port `9998`, with configurable checkpoint, vocab and reference audio.
- **Fine-tuning tools:**
  - dataset preparation scripts (CSV + WAVs, LJSpeech, LibriTTS, Emilia, WenetSpeech4TTS)
  - Hydra training configs
  - `extend_vocab_embed.py`, which adds new characters such as Devanagari to a pretrained vocabulary
- **Evaluation scripts** for WER, speaker similarity (ECAPA-TDNN) and UTMOS.
- **Protobuf contract sync.** `update_protos.py` regenerates the Python protobuf classes from the shared proto repo.

## Tech Stack

| Layer | Technology |
|---|---|
| Model | F5-TTS / E2-TTS (flow matching, DiT/UNet-T), Vocos vocoder |
| ML | PyTorch, torchaudio, accelerate, x-transformers, ema-pytorch, Hydra |
| Messaging | Kafka (`kafka-python`, SASL/SCRAM-SHA-512 + SSL), Protocol Buffers |
| Observability | OpenTelemetry SDK + OTLP exporters (traces, metrics, logs) |
| Storage | Local disk, AWS S3 (`boto3`) |
| UIs | Gradio (upstream inference/fine-tune apps), Streamlit (`a.py`) |
| Eval | faster-whisper, FunASR, jiwer, UTMOS, ECAPA-TDNN |
| Runtime | Python 3.10, Ubuntu 22.04 Docker image, CUDA GPU |

## Architecture

```mermaid
flowchart LR
    P["Upstream service<br/>(producer)"] -- "ServiceRequestEvent<br/>(protobuf)" --> KIN[("Kafka<br/>consume topic")]
    KIN --> C["KafkaQueueConsumer<br/>kafka_utils/kafka_consumer_utils.py"]
    C --> INF["F5TTSInference<br/>kafka_inf.py<br/>(cached model + vocoder)"]
    INF --> CK[("Checkpoint<br/>.safetensors + vocab.txt")]
    INF --> OUT["WAV file / S3 URL"]
    C -- "ServiceResponseEvent<br/>(tts_location, status)" --> KOUT[("Kafka<br/>publish topic")]
    C -. "OTLP traces / metrics / logs" .-> OT["OpenTelemetry<br/>collector"]

    subgraph Dev tools
        S["socket_server.py<br/>TCP :9998 streaming"]
        ST["a.py<br/>Streamlit demo"]
        B["test.py<br/>Excel → batch → S3"]
        FT["train/finetune_cli.py"]
    end
    CK --- S & ST & B
    FT --> CK
```

**Request lifecycle (Kafka worker):**

1. The consumer polls the consume topic and deserializes the protobuf `ServiceRequestEvent`.
2. It calls `F5TTSInference.infer(ref_file, ref_text, gen_text, …)`, which preprocesses the reference clip (cached), runs flow-matching inference and vocodes the result.
3. It builds a `ServiceResponseEvent` containing the `TtsResponse` (file path + URL + transliterated text), or an `ExceptionResponse` on error.
4. It publishes the response event and **commits the Kafka offset** only after the publish succeeds.

## Directory Structure

```text
.
├── README.md
├── .gitignore
├── a.py                          # ▶ Streamlit demo: upload ref .wav + text → choose checkpoint → generate
├── test.py                       # ▶ Batch: read Excel rows → run f5-tts_infer-cli per row → upload to S3
├── update_protos.py              # ▶ Pull shared .proto files and regenerate Python protobuf classes
└── F5-TTS/                       # F5-TTS package (upstream code + service additions)
    ├── pyproject.toml            # Package `f5-tts` 0.5.1, CLI entry points
    ├── Dockerfile                # Ubuntu 22.04 + Python 3.10 + Kafka + OpenTelemetry → runs the Kafka consumer
    ├── LICENSE                   # MIT (upstream code)
    ├── trans.py                  # Small pandas helper for reading a transliteration Excel sheet
    ├── ckpts/                    # Checkpoint utilities (weights themselves are not committed)
    │   ├── check.py              #   Inspect checkpoint keys/shapes
    │   ├── load.py               #   Load a checkpoint for testing
    │   ├── extend_vocab_embed.py #   Extend text-embedding table for new vocab (e.g. Hindi chars)
    │   └── shrinK.py             #   Strip optimizer state → smaller inference checkpoint
    └── src/f5_tts/
        ├── kafka_inf.py          # F5TTSInference: cached model/vocoder, ref-audio cache, infer()
        ├── socket_server.py      # ▶ TCP streaming TTS server (default :9998)
        ├── api.py                # Upstream Python API (F5TTS class)
        ├── kafka_utils/
        │   ├── kafka_consumer_utils.py   # ▶ Kafka consumer service + OpenTelemetry (Docker CMD)
        │   ├── kafka_producer_utils.py   # KafkaQueuePublisher
        │   ├── kafka_configuration.py    # Reads config.yaml (servers, SASL/SSL, topics)
        │   ├── kafka_test_data.py        # Sample request for local testing
        │   ├── config.yaml               # Kafka/OTel config (contains credentials, NOT committed)
        │   └── proto/                    # Generated protobuf classes (request/response/workflow…)
        ├── configs/              # Hydra training configs: F5TTS_/E2TTS_ Base/Small
        ├── model/                # CFM, backbones (DiT, MMDiT, UNet-T), dataset, trainer
        ├── train/
        │   ├── finetune_cli.py   # ▶ Fine-tune / train CLI
        │   ├── finetune_gradio.py# Gradio fine-tuning UI (upstream)
        │   ├── train.py          # Hydra training entry (upstream)
        │   └── datasets/         # prepare_csv_wavs.py, prepare_ljspeech.py, prepare_emilia.py, …
        ├── infer/
        │   ├── infer_cli.py      # ▶ `f5-tts_infer-cli`
        │   ├── infer_gradio.py   # ▶ `f5-tts_infer-gradio`
        │   ├── speech_edit.py    # Speech editing demo
        │   ├── utils_infer.py    # Shared inference helpers
        │   └── examples/         # Reference clips + TOML examples + vocab.txt
        ├── eval/                 # WER / SIM / UTMOS evaluation scripts
        └── scripts/              # Param/FLOP counter, epoch calculator
```

## File Reference

| File | Purpose | How / when to run |
|---|---|---|
| ▶ `F5-TTS/src/f5_tts/kafka_utils/kafka_consumer_utils.py` | Production Kafka TTS worker | `cd F5-TTS/src/f5_tts && python -m kafka_utils.kafka_consumer_utils` (the Docker CMD wraps it in `opentelemetry-instrument`) |
| ▶ `F5-TTS/src/f5_tts/socket_server.py` | Low-latency streaming over TCP | `python socket_server.py --port 9998 --ckpt_file <ckpt> --vocab_file <vocab> --ref_audio <wav> --ref_text "<text>"` |
| ▶ `f5-tts_infer-cli` | One-off generation from the CLI | `f5-tts_infer-cli --model F5-TTS --ckpt_file <ckpt> --vocab_file <vocab> --ref_audio ref.wav --ref_text "…" --gen_text "…"` |
| ▶ `f5-tts_infer-gradio` | Upstream web UI | `f5-tts_infer-gradio --port 7860` |
| ▶ `F5-TTS/src/f5_tts/train/finetune_cli.py` | Fine-tuning | `accelerate launch src/f5_tts/train/finetune_cli.py --finetune --dataset_name <name> --pretrain <ckpt> …` |
| `F5-TTS/src/f5_tts/train/datasets/prepare_csv_wavs.py` | Build a training dataset from a CSV + WAVs | `python prepare_csv_wavs.py <input_dir> <output_dir>` |
| ▶ `a.py` | Streamlit demo | `streamlit run a.py` |
| ▶ `test.py` | Batch generation from Excel, with upload to S3 | `python test.py` (edit the Excel path, bucket and checkpoint dict first) |
| ▶ `update_protos.py` | Regenerate protobuf classes | `python update_protos.py` (needs access to the proto repo + `grpcio-tools`) |
| `F5-TTS/ckpts/extend_vocab_embed.py` | Add new characters to a pretrained model | `python extend_vocab_embed.py` (edit paths inside) |
| `F5-TTS/ckpts/shrinK.py` | Make a smaller inference-only checkpoint | `python shrinK.py` |

## Getting Started

### Prerequisites

- Linux with an NVIDIA GPU (CUDA) and **Python 3.10**
- `ffmpeg` and `sox`
- For the Kafka worker: access to a Kafka cluster (SASL/SCRAM + SSL) and an OpenTelemetry collector (optional)
- For `test.py`: AWS credentials with access to an S3 bucket

### Install

```bash
git clone https://github.com/SprshGupta/f5-tts.git
cd f5-tts

python3.10 -m venv .venv
source .venv/bin/activate

pip install -e ./F5-TTS                    # installs f5-tts + CLI entry points
pip install kafka-python protobuf boto3 streamlit tensorboard
pip install --upgrade gradio
# optional evaluation extras
pip install -e "./F5-TTS[eval]"
```

The original setup notes also call for a **custom Whisper fork**, used for transcribing reference audio. Install it alongside if you have access to it.

### Model checkpoints

**Base model:** the pretrained weights are on Hugging Face at [`SWivid/F5-TTS`](https://huggingface.co/SWivid/F5-TTS). `socket_server.py` downloads `F5TTS_Base/model_1200000.safetensors` automatically through `cached_path`.

**Fine-tuned checkpoints:** keep them out of git. The `.gitignore` excludes them. Store them under `F5-TTS/ckpts/<name>/` like this:

```text
F5-TTS/ckpts/
└── F5TTS_Base/
    ├── model_last.safetensors
    └── vocab.txt
```

### Kafka configuration

`F5-TTS/src/f5_tts/kafka_utils/config.yaml` is **not committed** because it holds credentials. Create it with this structure:

```yaml
kafka:
  bootstrap-servers: <host:port>
  properties:
    ssl:
      truststore:
        password: ${TRUSTSTORE_PASSWORD}
    security:
      protocol: SASL_SSL
    sasl:
      mechanism: SCRAM-SHA-512
      jaas:
        config: org.apache.kafka.common.security.scram.ScramLoginModule required username='<user>' password='<password>';
  consume_topic_name_prod_env: <topic>
  consume_group_id_prod_env:   <group>
  publish_topic_name_prod_env: <topic>
  consume_topic_name_test_env: <topic>
  consume_group_id_test_env:   <group>
  publish_topic_name_test_env: <topic>
otel:
  endpoint: <otlp-endpoint>
  disabled: false
```

Place the CA certificate and truststore (`ca-cert.pem`, `client.truststore.pem`) in `kafka_utils/` as well. They are also git-ignored.

### Environment variables

| Variable | Description |
|---|---|
| `OTEL_EXPORTER_ENDPOINT` | OTLP endpoint (Docker default: in-cluster collector on `:4318`) |
| `OTEL_SERVICE_NAME`, `OTEL_RESOURCE_ATTRIBUTES` | Service identity in traces |
| `OTEL_METRIC_EXPORT_INTERVAL` | Metric export interval (default `10s`) |
| `K8S_NAMESPACE`, `HOSTNAME` | Added to the telemetry resource attributes |
| `spring.profiles.active` | `dev`/`prod`. Selects the test or prod topics. |
| `TRUSTSTORE_PASSWORD` | Referenced from `config.yaml` |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_DEFAULT_REGION` | For `test.py` uploads to S3 |

## How to Run

### Kafka TTS worker (local)

```bash
cd F5-TTS/src/f5_tts
python -m kafka_utils.kafka_consumer_utils
```

### Kafka TTS worker (Docker)

```bash
cd F5-TTS
docker build -t f5-tts-consumer .
docker run --gpus all \
  -e OTEL_EXPORTER_ENDPOINT=http://otel-collector:4318 \
  -v $(pwd)/ckpts:/app/ckpts \
  f5-tts-consumer
```

### Streaming socket server

```bash
cd F5-TTS/src/f5_tts
python socket_server.py --host 0.0.0.0 --port 9998
```

### Quick generation (CLI)

```bash
f5-tts_infer-cli --model F5-TTS \
  --ref_audio F5-TTS/src/f5_tts/infer/examples/basic/basic_ref_en.wav \
  --ref_text "Some call me nature, others call me mother nature." \
  --gen_text "Hello, this is a test of the voice service."
```

### Streamlit demo

```bash
streamlit run a.py
```

### Fine-tuning

```bash
cd F5-TTS
python src/f5_tts/train/datasets/prepare_csv_wavs.py <wavs_and_metadata_dir> data/<name>_char
accelerate launch src/f5_tts/train/finetune_cli.py \
  --finetune --dataset_name <name> --pretrain <base.safetensors> \
  --learning_rate 1e-5 --epochs 100 --logger tensorboard
```

## Usage / Message Contract

**Request event:** `ServiceRequestEvent.tts.whilter_tts_request`. Its main fields are:
- `gen_text`: the text to speak
- reference audio and reference text
- the model or voice selection

**Response event:** `ServiceResponseEvent`

| Case | Fields set |
|---|---|
| Success | `response_type = RESPONSE_TYPE_TTS`<br/>`tts_response.tts_location.file_path`: local path<br/>`tts_response.tts_location.url`: audio URL<br/>`tts_response.transliterated_text`<br/>`tts_status = TTS_STATUS_COMPLETE` |
| Failure | `exception_response{service, message}`<br/>`tts_status = TTS_STATUS_ERROR` |

The original request is echoed in `service_response_event.service_request_event`.

The protobuf classes in `kafka_utils/proto/` are generated by `update_protos.py`; don't edit them by hand.

## Configuration

| Where | What |
|---|---|
| `kafka_utils/config.yaml` | Kafka servers, SASL/SSL, test/prod topics and groups, OTel |
| `Dockerfile` `ENV` | OpenTelemetry exporter settings, service name |
| `kafka_inf.py` | Default checkpoint/vocab paths, device, model type (`F5-TTS`) |
| `configs/*.yaml` | Hydra configs for training: model size, mel settings, optimizer |
| `a.py`, `test.py` → `checkpoint_dict` | Name → `{ckpt, vocab}` mapping for the demo and batch tools |

## Deployment

- `F5-TTS/Dockerfile` builds an **Ubuntu 22.04 / Python 3.10** image with ffmpeg, sox, the AWS CLI, Kafka, protobuf and the OpenTelemetry instrumentation. It installs the package in editable mode.
- The CMD is `opentelemetry-instrument … python -m kafka_utils.kafka_consumer_utils`, exporting OTLP traces, metrics and logs to an in-cluster collector. The image is designed for a Kubernetes deployment with a GPU node.

## Troubleshooting / Notes

- **Credentials.** `kafka_utils/config*.yaml`, `*.jks`, `*.p12` and `*.pem` are git-ignored on purpose. Never commit real Kafka passwords or truststores, and rotate any that were shared before.
- **Hard-coded paths.** `a.py` and `test.py` reference checkpoint paths such as `./F5-TTS/ckpts/...` and an Excel file. Adjust them for your machine.
- **Proto repo access.** `update_protos.py` clones a private proto repository, so you need access to it, or copy the generated `proto/` folder.
- **Scratch files.** `infer/untitled.py`, `train/datasets/a.py` and the Jupyter checkpoint folders are leftover experiments.
- **GPU memory.** The worker keeps one model and vocoder in memory per process, so scale with processes or pods, not threads.

## Credits & License

- Built on [**F5-TTS**](https://github.com/SWivid/F5-TTS) by SWivid et al. The upstream code is MIT-licensed (see `F5-TTS/LICENSE`). The **pretrained F5-TTS weights are CC-BY-NC-4.0** because of their Emilia training data, which rules out commercial use of those weights.
- [Vocos](https://github.com/gemelo-ai/vocos) vocoder.
