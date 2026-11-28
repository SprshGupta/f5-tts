import json

class TTSRequest:
    """
    This class is responsible for generating test data for testing

    Created by Manish, 16 April, 2025   
    """
    def __init__(self, ref_audio: str, ref_text: str, gen_text: str,
                 bucket_name: str = "", folder_path: str = "", remove_silence: bool = False):
        self.ref_audio = ref_audio  # Local file path
        self.ref_text = ref_text
        self.gen_text = gen_text
        self.bucket_name = bucket_name
        self.folder_path = folder_path
        self.remove_silence = remove_silence

class Text_to_Speech:
    def __init__(self, tts_request):
        # The consumer expects a list inside text_to_speech_data
        self.text_to_speech_data = [tts_request]

class ServiceRequestEvent:
    def __init__(self, tts_request):
        self.tts_request = tts_request
        # Add a new attribute to wrap tts_request in the required structure.
        self.tts = Text_to_Speech(tts_request)
        self.tts.whilter_tts_request = tts_request

class RequestValue:
    def __init__(self, service_request_event):
        self.service_request_event = service_request_event

class RequestObj:
    def __init__(self, value):
        self.value = value

def serialize(obj):
    if isinstance(obj, list):
        return [serialize(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: serialize(value) for key, value in obj.items()}
    elif hasattr(obj, '__dict__'):
        return {key: serialize(value) for key, value in obj.__dict__.items()}
    else:
        return obj

class TestKafkaData():
    def __init__(self):
        # Use a local file path for ref_audio
        local_audio_path = "/Users/manishpathak/Downloads/heysarita_1.wav"
        tts_request = TTSRequest(
            ref_audio=local_audio_path,
            ref_text="हे सरिता",
            gen_text="लोन लेना बस एक चैट जितना सिंपल।",
            bucket_name="company-garden",
            folder_path="tts_test",
            remove_silence=True,
        )
        service_request_event = ServiceRequestEvent(tts_request)
        request_value = RequestValue(service_request_event)
        request_obj = RequestObj(request_value)
        self.dummy_data = [request_obj]

    def get_dummy_data(self):
        return self.dummy_data

if __name__ == "__main__":
    get_dummy_data = TestKafkaData()
    dummy_data = get_dummy_data.get_dummy_data()
    serialized_data = serialize(dummy_data[0])
    json_output = json.dumps(serialized_data, indent=2, ensure_ascii=False)
    print(json_output)