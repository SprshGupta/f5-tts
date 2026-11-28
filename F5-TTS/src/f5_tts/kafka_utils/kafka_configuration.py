import os
import yaml
import re

class KafkaConfig:
    """
    This class load the Kafka config yaml file and stores the configuraion
    
    Created by Shashadhar , oct-12-2024
    """
    
    def __init__(self, config_file='config.yaml'):
        """ Initialize the Kafka configuration

        Args:
            config_file (str, optional): Kafka configuration. Defaults to 'config.yaml'.
        """
        self.load_yaml_with_env_vars(config_file)

    def load_environment_variables(self):
        """
        Load environment variable used for testing
        """
        #os.environ.setdefault('KAFKA_HOST', '')  # Replace with your actual host if necessary
        #os.environ.setdefault('TRUSTSTORE_PASSWORD', '')  # Replace with your actual password if necessary

    def load_yaml_with_env_vars(self,file_path):
        
        def expandvars_with_default(value):
            pattern = r'\${(.*?):(.*?)}'
    
            # Function to process each match
            def replace_var(match):
                var_name = match.group(1)
                default_value = match.group(2)
                expanded_value = os.getenv(var_name, default_value)
                return expanded_value

            # Replace the pattern in the string
            return re.sub(pattern, replace_var, value) 
        
        def recursive_expandvars(config):
            if isinstance(config, dict):
                # Iterate over the dictionary items
                for key, value in config.items():
                    config[key] = recursive_expandvars(value)  # Recursively expand for nested dictionaries
            elif isinstance(config, str):
                result = expandvars_with_default(config)
                if "," in result:
                    return result.split(",")
                else:
                    return result
            return config   
        
        curr_dir = os.path.abspath(os.path.join(os.path.dirname(__file__)))
        file_config = os.path.join(curr_dir,file_path)
        with open(file_config, 'r') as file:
           config = yaml.safe_load(file)

        self.config = recursive_expandvars(config) 
        self.kafka_config = self.config['kafka']  
    
    def load_config(self, config_file):
        """ Loads the configuration
         
        Args:
            config_file (_type_): The config file to load
        """
        curr_dir = os.path.abspath(os.path.join(os.path.dirname(__file__)))
        file_config = os.path.join(curr_dir,config_file)
        with open(file_config, 'r') as file:
            self.config = yaml.safe_load(file)
        self.kafka_config = self.config['kafka']

    def get_bootstrap_servers(self):
        return self.kafka_config['bootstrap-servers']

    def get_security_protocol(self):
        return self.kafka_config['properties']['security']['protocol']

    def get_sasl_mechanism(self):
        return self.kafka_config['properties']['sasl']['mechanism']

    def get_sasl_credentials(self):
        sasl_config = self.kafka_config['properties']['sasl']['jaas']['config']
        username = sasl_config.split("username='")[1].split("'")[0]
        password = sasl_config.split("password='")[1].split("'")[0]
        return (username, password)

    def get_truststore_password(self):
        return self.kafka_config['properties']['ssl']['truststore']['password']

    def get_consume_topic_prod(self):
        return self.kafka_config['consume_topic_name_prod_env']
    
    def get_consume_group_id_prod(self):
        return self.kafka_config['consume_group_id_prod_env']
    
    def get_publish_topic_prod(self):
        return self.kafka_config['publish_topic_name_prod_env']
    
    def get_consume_topic_test(self):
        return self.kafka_config['consume_topic_name_test_env']
    
    def get_consume_group_id_test(self):
        return self.kafka_config['consume_group_id_test_env']
    
    def get_publish_topic_test(self):
        return self.kafka_config['publish_topic_name_test_env']
    
    
if __name__ == "__main__":
    kafka_config = KafkaConfig()
    print(f"kafka_config")