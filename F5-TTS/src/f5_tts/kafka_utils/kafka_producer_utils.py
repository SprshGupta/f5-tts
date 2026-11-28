from kafka import KafkaProducer
from kafka.errors import KafkaError
import f5_tts.kafka_utils.kafka_configuration as kafka_configuration
import os, ssl

file_dir = os.path.abspath(os.path.join(os.path.dirname(__file__)))
ca_file = os.path.join(file_dir, "ca-cert.pem")


# Define the Protobuf serializer
def protobuf_serializer(message_obj):
    return message_obj.SerializeToString()


class KafkaQueuePublisher(KafkaProducer):
    """ Kafka producer class
    Created by Shashadhar on Oct-03-2024
    Args:
        KafkaProducer : KafkaProducer
    """

    def __init__(self,
                 value_serializer=protobuf_serializer,
                 kafka_config: kafka_configuration.KafkaConfig = None,
                 publish_topic=''
                 ):
        """ Initialization of Kafka producer

        Args:
            bootstrap_servers (str, optional): _description_. Defaults to 'localhost:9092'.
            publish_topic (str, optional): _description_. Defaults to 'repo_knowledge_change'.
            value_serializer (_type_, optional): _description_. Defaults to lambdax:json.dumps(x).encode('utf-8').
        """
        self.server = kafka_config.get_bootstrap_servers()
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        super().__init__(bootstrap_servers=kafka_config.get_bootstrap_servers(),
                         value_serializer=value_serializer,
                         security_protocol=kafka_config.get_security_protocol(),
                         sasl_mechanism=kafka_config.get_sasl_mechanism(),
                         sasl_plain_username=kafka_config.get_sasl_credentials()[0],
                         sasl_plain_password=kafka_config.get_sasl_credentials()[1],
                         ssl_cafile=ca_file,
                         ssl_context=ssl_context,
                         max_block_ms=60000  # ms
                         )
        self.publish_topic = publish_topic

    def publish_request(self, message=None):
        """AI is creating summary for publish_request

        Args:
            message (Proto event, optional): proto event message to publish. Defaults to None.

        Returns:
            Response dict: Response dict
        """
        record_metadata = self.send(self.publish_topic, message)
        self.flush()
        response = {
            "message": message,
            "topic": record_metadata.value.topic,
            "offset": record_metadata.value.offset,
            "failed": record_metadata.failed(),
            "failure": str(record_metadata.failure) if record_metadata.failed() else ''
        }
        return response

    def publish_requests(self, topic, messages=[]):
        for message in messages:
            record_metadata = self.send(topic, message)
        self.flush()
        response = {
            "message": message,
            "topic": record_metadata.value.topic,
            "offset": record_metadata.value.offset,
            "failed": record_metadata.failed(),
            "failure": str(record_metadata.failure) if record_metadata.failed() else ''
        }
        return response

    def publish_change(self, message=None):
        result = None
        try:
            result = self.send(self.publish_topic, message)
            result = result.get(timeout=10)  # Wait for the send to complete
            print(f"Message sent successfully: {result}")
        except KafkaError as ex:
            print("Error pubishing message:{ex}")
            result = None
        finally:
            self.flush()

        return result


if __name__ == '__main__':
    pass