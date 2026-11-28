import logging
import os
import ssl
import sys
import time
import traceback

import f5_tts.kafka_utils.kafka_test_data as kafka_test_data
import f5_tts.kafka_utils.proto.main_pb2 as main_proto
import f5_tts.kafka_utils.proto.service.response_pb2 as response_proto
import f5_tts.kafka_utils.proto.status_pb2 as status_proto
import f5_tts.kafka_utils.proto.utils_pb2 as utils_proto
from f5_tts.kafka_utils.kafka_configuration import KafkaConfig
from f5_tts.kafka_utils.kafka_producer_utils import KafkaQueuePublisher
from kafka import KafkaConsumer
from kafka.coordinator.assignors.roundrobin import RoundRobinPartitionAssignor

# OpenTelemetry imports
from opentelemetry import trace, metrics, propagate
from opentelemetry.sdk.resources import Resource, SERVICE_NAME
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter as OTLPGrpcSpanExporter
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.propagate import set_global_textmap
from opentelemetry.propagators.composite import CompositePropagator


from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry._logs import set_logger_provider

try:
    from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
except ImportError:
    try:
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
    except ImportError:
        OTLPLogExporter = None


try:
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    from opentelemetry.baggage.propagation import W3CBaggagePropagator as BaggagePropagator
except ImportError:
    try:
        from opentelemetry.propagators.tracecontext import TraceContextTextMapPropagator
        from opentelemetry.propagators.baggage import BaggagePropagator
    except ImportError:
        logging.warning("Could not import specific propagators, using basic propagation")
        TraceContextTextMapPropagator = None
        BaggagePropagator = None


otlp_endpoint = os.getenv("OTEL_EXPORTER_ENDPOINT", "http://alloy.alloy.svc.cluster.local:4318")
metric_export_interval = os.getenv("OTEL_METRIC_EXPORT_INTERVAL", "10s")
spring_app_name = os.getenv("spring.application.name", "f5-tts-consumer")
k8s_namespace = os.getenv("K8S_NAMESPACE", "default")
deployment_env = os.getenv("spring.profiles.active", "dev")


metric_interval_sec = int(metric_export_interval.replace("s", ""))

resource = Resource.create({
    SERVICE_NAME: spring_app_name,
    "namespace.name": k8s_namespace,
    "host.name": os.getenv("HOSTNAME", "localhost"),
    "service.version": "1.0.0",
    "deployment.environment": deployment_env,
    "process.command_args": " ".join(sys.argv)
})

# ---------------- TRACE SETUP ----------------
trace_provider = TracerProvider(resource=resource)

# OTLP Trace Exporter
if otlp_endpoint.startswith("http"):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    otlp_trace_exporter = OTLPSpanExporter(endpoint=f"{otlp_endpoint}/v1/traces")
else:
    otlp_trace_exporter = OTLPGrpcSpanExporter(endpoint=otlp_endpoint, insecure=True)

trace_provider.add_span_processor(BatchSpanProcessor(otlp_trace_exporter))
trace.set_tracer_provider(trace_provider)
tracer = trace.get_tracer(__name__)


if otlp_endpoint.startswith("http"):
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

    metric_exporter = OTLPMetricExporter(endpoint=f"{otlp_endpoint}/v1/metrics")
else:
    metric_exporter = OTLPMetricExporter(endpoint=otlp_endpoint, insecure=True)

reader = PeriodicExportingMetricReader(metric_exporter, export_interval_millis=metric_interval_sec * 1000)
meter_provider = MeterProvider(resource=resource, metric_readers=[reader])
metrics.set_meter_provider(meter_provider)


if OTLPLogExporter:
    logger_provider = LoggerProvider(resource=resource)

    # Create log exporter
    if otlp_endpoint.startswith("http"):
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter

        log_exporter = OTLPLogExporter(endpoint=f"{otlp_endpoint}/v1/logs")
    else:
        log_exporter = OTLPLogExporter(endpoint=otlp_endpoint, insecure=True)

    # Add log processor
    logger_provider.add_log_record_processor(BatchLogRecordProcessor(log_exporter))
    set_logger_provider(logger_provider)

    # Create OpenTelemetry logging handler
    otel_handler = LoggingHandler(level=logging.INFO, logger_provider=logger_provider)

    # Configure Python logging to use OpenTelemetry
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),  # Console output
            otel_handler  # OpenTelemetry handler for Grafana
        ]
    )
else:
    # Fallback to basic logging if OTLP log exporter is not available
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logging.warning("OTLP Log Exporter not available, logs will not be sent to Grafana")

# Get logger for this module
logger = logging.getLogger(__name__)


propagators = []
if TraceContextTextMapPropagator:
    propagators.append(TraceContextTextMapPropagator())
if BaggagePropagator:
    propagators.append(BaggagePropagator())

if propagators:
    set_global_textmap(CompositePropagator(propagators))
else:
    logging.warning("No propagators available, using default propagation")

# Add parent directory to sys.path
try:
    parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    logger.info(f"parent dir:{parent_dir}")
    sys.path.insert(0, parent_dir)
except Exception as e:
    logger.error(f"Error while setting parent directory path: {e}")
    logger.error(traceback.format_exc())

from kafka_inf import F5TTSInference

file_dir = os.path.abspath(os.path.join(os.path.dirname(__file__)))
ca_file = os.path.join(file_dir, "ca-cert.pem")


# Define the Protobuf deserializer
def protobuf_deserializer(message_bytes):
    try:
        request_data = main_proto.Event()
        request_data.ParseFromString(message_bytes)
        logger.info(f"Deserialized data:\n{request_data}")
        return request_data
    except Exception as ex:
        logger.error("Failed to deserialize protobuf message.")
        logger.error(traceback.format_exc())
        return None


class KafkaQueueConsumer(KafkaConsumer):
    """Kafka Consumer class with OpenTelemetry logging"""

    def __init__(self, bootstrap_server='localhost:9092', consume_topic='', group_id='', publish_topic='',
                 kafka_config: KafkaConfig = None, value_deserializer=lambda x: x):
        """Initialize the Kafka consumer class"""

        try:
            self.server = bootstrap_server
            self.request_consume_topic = consume_topic
            self.kafka_config = kafka_config
            self.group_id = group_id
            self.publish_topic = publish_topic
            self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            super().__init__(bootstrap_servers=self.server,
                             auto_offset_reset='latest',
                             enable_auto_commit=False,
                             value_deserializer=value_deserializer,
                             group_id=self.group_id,
                             security_protocol=kafka_config.get_security_protocol(),
                             sasl_mechanism=kafka_config.get_sasl_mechanism(),
                             sasl_plain_username=kafka_config.get_sasl_credentials()[0],
                             sasl_plain_password=kafka_config.get_sasl_credentials()[1],
                             ssl_context=ssl_context,
                             ssl_cafile=ca_file,
                             max_poll_interval_ms=180000,
                             max_poll_records=10,
                             heartbeat_interval_ms=2000,
                             session_timeout_ms=200000,
                             partition_assignment_strategy=[
                                 RoundRobinPartitionAssignor
                             ])
            self.subscribe(topics=[self.request_consume_topic])
            self.tts_processor = F5TTSInference()
            self.producer = KafkaQueuePublisher(publish_topic=self.publish_topic, kafka_config=self.kafka_config)


            self.logger.info(f"KafkaQueueConsumer initialized successfully for topic: {consume_topic}")

        except Exception as e:
            self.logger.error("Error initializing KafkaQueueConsumer.")
            self.logger.error(traceback.format_exc())
            raise e

    def consume_request(self, test_data=False):
        """Gets the request to consume in terms of message"""
        try:
            if test_data:
                data = kafka_test_data.TestKafkaData().get_dummy_data()
                for message in data:
                    yield message
            else:
                for message in self:
                    yield message
        except Exception as e:
            self.logger.error("Error in consume_request method.")
            self.logger.error(traceback.format_exc())
            raise e

    def extract_trace_context_from_headers(self, kafka_headers):
        """Extract trace context from Kafka message headers"""
        if not kafka_headers:
            return {}

        header_dict = {}
        for key, value in kafka_headers:
            if isinstance(key, bytes):
                key = key.decode('utf-8')
            if isinstance(value, bytes):
                value = value.decode('utf-8')
            header_dict[key] = value
        return header_dict

    def run(self, test_data=False):
        """Main consumption loop with enhanced logging"""
        self.logger.info(f"Starting Kafka consumer for topic: {self.request_consume_topic}")

        for request_obj in self.consume_request(test_data):
            # Extract trace context from Kafka headers
            headers_dict = self.extract_trace_context_from_headers(request_obj.headers) if hasattr(request_obj,
                                                                                                   'headers') else {}
            parent_context = propagate.extract(headers_dict)

            with tracer.start_as_current_span("process_kafka_message", context=parent_context) as span:
                try:
                    # Print the request as JSON for clarity
                    tts_request = request_obj.value.service_request_event.tts.whilter_tts_request
                    print(tts_request)


                    self.logger.info(
                        "Processing TTS request",
                        extra={
                            "kafka_topic": self.request_consume_topic,
                            "kafka_partition": request_obj.partition,
                            "kafka_offset": request_obj.offset,
                            "request_text": tts_request.gen_text if hasattr(tts_request, 'gen_text') else 'N/A'
                        }
                    )

                    span.set_attribute("kafka.topic", self.request_consume_topic)
                    span.set_attribute("kafka.partition", request_obj.partition)
                    span.set_attribute("kafka.offset", request_obj.offset)
                    span.set_attribute("messaging.system", "kafka")
                    span.set_attribute("messaging.destination", self.request_consume_topic)

                    start_time = time.time()
                    response = self.tts_processor.process_request(payload=tts_request)
                    end_time = time.time()
                    processing_time = end_time - start_time

                    span.set_attribute("tts.processing_time", processing_time)
                    span.set_attribute("tts.status", response.get("status"))


                    self.logger.info(
                        "TTS processing completed",
                        extra={
                            "processing_time": f"{processing_time:.4f}",
                            "status": response.get("status"),
                            "output_path": response.get("local_path_for_saved_vid", "N/A")
                        }
                    )

                    if not test_data:
                        event = self.create_tts_response_event(request_obj, response)
                        result = self.producer.publish_change(event)
                        if result is None:
                            self.logger.error("Failed to publish response to Kafka")
                            span.set_status(trace.Status(trace.StatusCode.ERROR, "Publish failed"))
                        else:
                            self.logger.info("Successfully published response to Kafka")
                            span.add_event("Kafka commit successful")
                            span.set_status(trace.Status(trace.StatusCode.OK))
                            self.commit()
                            self.logger.info("Kafka offset committed successfully")

                except Exception as e:
                    self.logger.error(f"Error processing Kafka message: {str(e)}", exc_info=True)
                    span.add_event("Kafka processing Failed")
                    span.record_exception(e)
                    span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
                    continue

    def create_tts_response_event(self, request_obj, response):
        """Create the tts response event"""
        try:
            event = request_obj.value
            service_response_event = response_proto.ServiceResponseEvent()
            if response["status"] == "200":
                text_to_speech_status = status_proto.TtsStatus.TTS_STATUS_COMPLETE
                response_type = response_proto.ResponseType.RESPONSE_TYPE_TTS
                service_response_event.response_type = response_type
                text_to_speech_response = response_proto.TtsResponse()
                file_location = utils_proto.FileLocation()
                file_location.file_path = response["local_path_for_saved_vid"]
                file_location.url = response['output_audio']
                text_to_speech_response.transliterated_text = request_obj.value.service_request_event.tts.whilter_tts_request.gen_text
                text_to_speech_response.tts_location.CopyFrom(file_location)
                text_to_speech_response.tts_status = text_to_speech_status
                service_response_event.tts_response.CopyFrom(text_to_speech_response)
            else:
                exception_response = response_proto.ExceptionResponse()
                exception_response.service = "tts Service"
                exception_response.message = response["message"]
                text_to_speech_status = status_proto.TtsStatus.TTS_STATUS_ERROR
                service_response_event.exception_response.CopyFrom(exception_response)

            service_response_event.service_request_event.CopyFrom(request_obj.value.service_request_event)
            event.service_response_event.CopyFrom(service_response_event)

            self.logger.debug("TTS response event created successfully")
            return event

        except Exception as e:
            self.logger.error("Error in create_tts_response_event.", exc_info=True)
            raise e


if __name__ == '__main__':
    # get the param if running in test env or prod env
    env = "test"
    if len(sys.argv) > 1:
        env = sys.argv[1]
        logger.info(f"Environment: {env}")

    kafka_config = KafkaConfig()

    if env == "test":
        logger.info("Initializing Test Topic Kafka Consumer and Producer")
        kafka_q_consumer = KafkaQueueConsumer(bootstrap_server=kafka_config.get_bootstrap_servers(),
                                              consume_topic=kafka_config.get_consume_topic_test(),
                                              publish_topic=kafka_config.get_publish_topic_test(),
                                              group_id=kafka_config.get_consume_group_id_test(),
                                              value_deserializer=protobuf_deserializer,
                                              kafka_config=kafka_config)
    else:
        logger.info("Initializing Prod Topic Kafka Consumer and Producer")
        kafka_q_consumer = KafkaQueueConsumer(bootstrap_server=kafka_config.get_bootstrap_servers(),
                                              consume_topic=kafka_config.get_consume_topic_prod(),
                                              publish_topic=kafka_config.get_publish_topic_prod(),
                                              group_id=kafka_config.get_consume_group_id_prod(),
                                              value_deserializer=protobuf_deserializer,
                                              kafka_config=kafka_config)

    logger.info("Starting Kafka consumer...")
    kafka_q_consumer.run(test_data=False)