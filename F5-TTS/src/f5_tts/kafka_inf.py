import os
import tomli
import argparse
import numpy as np
import soundfile as sf
from pathlib import Path
from importlib.resources import files
from omegaconf import OmegaConf
import time
import uuid
import glob
import shutil
import torch
import pdb
from pydub import AudioSegment
from f5_tts.infer.utils_infer import (
    hop_length,
    infer_process,
    load_model,
    load_vocoder,
    preprocess_ref_audio_text,
    remove_silence_for_generated_wav,
    adjust_speed_for_generated_wav,
    save_spectrogram,
    target_sample_rate,
    fix_audio_duration,
)
from f5_tts.model import DiT
# from f5_tts.model.utils import seed_everything

# --- Configuration ---
model_name = "F5-TTS"
model_cfg_path = "./configs/F5TTS_Base_train.yaml"
ckpt_dir = "./ckpts"
vocab_file = os.path.join(ckpt_dir, "vocab.txt")

def find_checkpoint_file(ckpt_dir="./ckpts"):
    # Look for .safetensors or .pt files in the checkpoint directory
    patterns = ["*.safetensors", "*.pt"]
    for pattern in patterns:
        files = glob.glob(os.path.join(ckpt_dir, pattern))
        if files:
            # Return the first match (or implement logic to pick the latest, etc.)
            return files[0]
    return None


# Usage:
ckpt_file = find_checkpoint_file(ckpt_dir)

if not ckpt_file:
    # S3 paths can be set as env variables or hardcoded here
    s3_ckpt = "s3://whilter-air-private/F5-TTS-RnD/11languages_except_english/11languages.safetensors"  # e.g. s3://mybucket/model_last.pt
    s3_vocab = "s3://whilter-air-private/F5-TTS-RnD/11languages_except_english/vocab.txt"  # e.g. s3://mybucket/vocab.txt
    if s3_ckpt and s3_vocab:
        print("No checkpoint found locally. Downloading from S3...")
        os.makedirs(ckpt_dir, exist_ok=True)
        os.system(f"aws s3 cp {s3_ckpt} {ckpt_dir}/")
        os.system(f"aws s3 cp {s3_vocab} {ckpt_dir}/")
        ckpt_file = find_checkpoint_file(ckpt_dir)
    if not ckpt_file:
        raise FileNotFoundError(f"No checkpoint file with .safetensors or .pt found in {ckpt_dir} and S3 download failed.")

config_path = os.path.join(files("f5_tts").joinpath("infer/examples/basic"), "basic.toml")
with open(config_path, "rb") as f:
    config = tomli.load(f)

mel_spec_type = config.get("vocoder_name", "vocos")
load_vocoder_from_local = config.get("load_vocoder_from_local", False)
default_target_rms = config.get("target_rms", 0.1)
default_cross_fade_duration = config.get("cross_fade_duration", 0.15)
default_nfe_step = config.get("nfe_step", 32)
default_cfg_strength = config.get("cfg_strength", 2)
default_sway_sampling_coef = config.get("sway_sampling_coef", -1)
default_speed = config.get("speed", 1)
# default_speed = os.getenv("TTS_speed")
default_fix_duration = float(os.getenv("fix_duration"))
default_remove_silence=config.get("remove_silence", False)
if mel_spec_type == "vocos":
    vocoder_local_path = "../checkpoints/vocos-mel-24khz"
elif mel_spec_type == "bigvgan":
    vocoder_local_path = "../checkpoints/bigvgan_v2_24khz_100band_256x"
else:
    vocoder_local_path = None

# --- Model/Vocoder Global Loading ---
# Load config
model_cfg = OmegaConf.load(model_cfg_path).model.arch

import torch

if torch.cuda.is_available():
    global_device = "cuda"
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    global_device = "xpu"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    global_device = "mps"
else:
    global_device = "cpu"

# Load vocoder and model globally
VOCODER = load_vocoder("vocos", False, None, global_device, None)
EMA_MODEL = load_model(DiT, model_cfg, ckpt_file, "vocos", vocab_file, "euler", True, global_device)

# --- F5TTSInference Class ---
class F5TTSInference:
    def __init__(
        self,
        model_type="F5-TTS",
        ckpt_file=ckpt_file,
        vocab_file=vocab_file,
        ode_method="euler",
        use_ema=True,
        vocoder_name=mel_spec_type,
        local_path=None,
        device=None,
        hf_cache_dir=None,
        # Default inference params
        target_rms=default_target_rms,
        cross_fade_duration=default_cross_fade_duration,
        nfe_step=default_nfe_step,
        cfg_strength=default_cfg_strength,
        sway_sampling_coef=default_sway_sampling_coef,
        speed=default_speed,
        fix_duration=default_fix_duration,
        remove_silence=default_remove_silence,
    ):
        # Device selection
        if device is not None:
            self.device = device
        else:
            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else "xpu"
                if hasattr(torch, "xpu") and torch.xpu.is_available()
                else "mps"
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                else "cpu"
            )
        self.device = global_device
        # Use global model and vocoder
        self.vocoder = VOCODER
        self.ema_model = EMA_MODEL
        # Store inference params
        self.target_rms = target_rms
        self.cross_fade_duration = cross_fade_duration
        self.nfe_step = nfe_step
        self.cfg_strength = cfg_strength
        self.sway_sampling_coef = sway_sampling_coef
        self.speed = speed
        self.fix_duration = fix_duration
        self.mel_spec_type = vocoder_name
        self.hop_length = hop_length
        self.target_sample_rate = target_sample_rate
        self.remove_silence = remove_silence
        # pdb.set_trace()
        # Audio caching system - cache of { ref_audio_basename: copied_path }
        self._ref_audio_cache = {}


    def infer(
        self,
        ref_file,
        ref_text,
        gen_text,
        show_info=print,
        target_rms=None,
        cross_fade_duration=None,
        nfe_step=None,
        cfg_strength=None,
        sway_sampling_coef=None,
        speed=None,
        fix_duration=None,
        remove_silence=False,
        file_wave=None,
        file_spect=None,
        # seed=-1,
    ):
        # Use defaults if not provided
        target_rms = target_rms if target_rms is not None else self.target_rms
        cross_fade_duration = cross_fade_duration if cross_fade_duration is not None else self.cross_fade_duration
        nfe_step = nfe_step if nfe_step is not None else self.nfe_step
        cfg_strength = cfg_strength if cfg_strength is not None else self.cfg_strength
        sway_sampling_coef = sway_sampling_coef if sway_sampling_coef is not None else self.sway_sampling_coef
        speed = speed if speed is not None else self.speed
        fix_duration = fix_duration if fix_duration is not None else self.fix_duration
        # pdb.set_trace()
        remove_silence = remove_silence if remove_silence is not False else self.remove_silence

        # pdb.set_trace()
        # Preprocess
        ref_file, ref_text = preprocess_ref_audio_text(ref_file, ref_text, device=self.device)

        # Inference
        wav, sr, spect, audio_quality = infer_process(
            ref_file,
            ref_text,
            gen_text,
            EMA_MODEL,
            VOCODER,
            self.mel_spec_type,
            show_info=show_info,
            target_rms=target_rms,
            cross_fade_duration=cross_fade_duration,
            nfe_step=nfe_step,
            cfg_strength=cfg_strength,
            sway_sampling_coef=sway_sampling_coef,
            speed=speed,
            fix_duration=fix_duration,
            device=self.device,
        )
        
        if file_wave is not None:
            sf.write(file_wave, wav, sr)
            if fix_duration:
                # pdb.set_trace()
                fix_audio_duration(file_wave,fix_duration)
                audio = AudioSegment.from_file(file_wave)
                wav = audio.get_array_of_samples()
                sr = audio.frame_rate
            if remove_silence:
                # pdb.set_trace()
                remove_silence_for_generated_wav(file_wave)
                
        if file_wave is not None:
            sf.write(file_wave, wav, sr)
            if speed!=1:
                # pdb.set_trace()
                adjust_speed_for_generated_wav(file_wave, speed=speed)
        if file_spect is not None:
            # pdb.set_trace()
            save_spectrogram(spect, file_spect)

        return wav, sr, spect, audio_quality

    def process_request(self, payload):
        # pdb.set_trace()  # For debugging purposes, remove in production
        args = argparse.Namespace(
            ref_audio=payload.ref_audio,
            ref_text=payload.ref_text,
            gen_text=payload.gen_text,
            bucket_name=payload.bucket_name,
            folder_path=payload.folder_path,
            remove_silence=payload.remove_silence,
        )
        print(args)

        request_id = str(f"{uuid.uuid4()}.wav")
        output_file_name = request_id

        try:
            result = self.run_inference(
                ref_audio=args.ref_audio,
                ref_text=args.ref_text,
                gen_text=args.gen_text,
                output_file_name=output_file_name,
                bucket_name=args.bucket_name,
                folder_path=args.folder_path,
                remove_silence=args.remove_silence,
            )
            return result
        except Exception as e:
            response = {
                "status": "500",
                "message": f"Error during inference: {str(e)}",
            }
            return response

    def run_inference(
        self,
        ref_audio,
        ref_text,
        gen_text,
        output_file_name,
        bucket_name,
        folder_path,
        remove_silence=False,
        output_dir=None,
    ):
        output_dir = os.getenv("WORKING_DIRECTORY", "test_outputs")
        print(f"[DEBUG] Using output_dir: {output_dir}")
        audio_folder = os.path.join(output_dir, "ref_audio_folder")
        os.makedirs(audio_folder, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)
        print(f"[DEBUG] Created/checked directories: {output_dir}, {audio_folder}")

        # --- Caching & eviction logic ---
        try:
            ref_audio_basename = os.path.basename(ref_audio)
            if ref_audio_basename not in self._ref_audio_cache:
                # Evict any previously cached file
                for old_path in self._ref_audio_cache.values():
                    try:
                        os.remove(old_path)
                    except OSError:
                        pass
                self._ref_audio_cache.clear()

                # Copy new reference audio
                ref_audio_copied = os.path.join(audio_folder, ref_audio_basename)
                cp_cmd = f'cp "{ref_audio}" "{ref_audio_copied}"'
                print(f"[DEBUG] Copying reference audio with command: {cp_cmd}")
                result = os.system(cp_cmd)
                if result != 0:
                    raise Exception(f"cp command failed with exit code {result}")
                print(f"[DEBUG] Cached new ref audio: {ref_audio_basename}")
                self._ref_audio_cache[ref_audio_basename] = ref_audio_copied
            else:
                ref_audio_copied = self._ref_audio_cache[ref_audio_basename]
                print(f"[DEBUG] Reusing cached ref audio for: {ref_audio_basename}")
        except Exception as e:
            print(f"[ERROR] Error while copying reference audio: {e}")
            return {
                "status": "500",
                "message": f"Error while copying reference audio: {e}",
                "output_audio": None,
                "local_path_for_saved_vid": None,
            }

        output_audio_path = os.path.join(output_dir, output_file_name)
        print(f"[DEBUG] Output audio will be saved to: {output_audio_path}")

        # Inference
        inference_start = time.time()
        try:
            print("[DEBUG] Starting inference...")
            wav, sr, _, audio_quality = self.infer(
                ref_file=ref_audio_copied,
                ref_text=ref_text,
                gen_text=gen_text,
                remove_silence=remove_silence,
                file_wave=output_audio_path,
            )
            print(f"[DEBUG] Inference completed. wav shape: {getattr(wav, 'shape', None)}, sr: {sr}, audio_quality: {audio_quality}")
        except Exception as e:
            print(f"[ERROR] Error while running inference: {e}")
            return {
                "status": "500",
                "message": f"Error while running inference: {e}",
                "output_audio": None,
                "local_path_for_saved_vid": None,
            }
        print(f"Time taken to generate the audio: {time.time() - inference_start:.2f} seconds")

        if remove_silence:
            print(f"[DEBUG] Removing silence from: {output_audio_path}")
            remove_silence_for_generated_wav(str(output_audio_path))
            print("Silence removed from the generated audio.")

        output_s3_path = f"s3://{bucket_name}/{folder_path}/{os.path.basename(output_audio_path)}"
        c1 = f"aws s3 cp {output_audio_path} {output_s3_path}"
        try:
            print(f"[DEBUG] Uploading to S3 with command: {c1}")
            result = os.system(c1)
            # Clean up only the audio_folder, not output_dir
            # shutil.rmtree(audio_folder, ignore_errors=True)
            if result != 0:
                print("[ERROR] Error uploading to S3")
                return {
                    "status": "500",
                    "message": "Error uploading to S3",
                    "output_audio": None,
                    "local_path_for_saved_vid": None,
                }
            print(f"[DEBUG] Uploaded to S3: {output_s3_path}")
        except Exception as e:
            print(f"[ERROR] Error while uploading the file to s3: {e}")
            # shutil.rmtree(audio_folder, ignore_errors=True)
            return {
                "status": "500",
                "message": f"Error while uploading the file to s3: {e}",
                "output_audio": None,
                "local_path_for_saved_vid": None,
            }

        # Always return both S3 and local paths for all audio qualities
        response = {
            "output_audio": output_s3_path,
            "local_path_for_saved_vid": output_audio_path,
            "status": "200",
            "message": "TTS inference completed successfully",
        }
    
        # if audio_quality == "ok":
        #     response.update({
        #         "status": "200",
        #         "message": "TTS inference completed successfully",
        #     })
        # elif audio_quality in ["low_rms", "low_peak_amplitude"]:
        #     response.update({
        #         "status": "69420",
        #         "message": f"Warning: Audio quality is {audio_quality}. Output may be too quiet or weak.",
        #     })
        # elif audio_quality == "silent":
        #     response.update({
        #         "status": "69420",
        #         "message": "Warning: Generated audio is silent.",
        #     })
        # else:
        #     response.update({
        #         "status": "69420",
        #         "message": f"Unknown audio quality: {audio_quality}",
        #     })
        print(f"[DEBUG] Final response: {response}")
        return response
