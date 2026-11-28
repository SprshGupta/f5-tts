import gradio as gr
import tempfile
import soundfile as sf
import torchaudio
import numpy as np
import os
import argparse
import torch
import onnxruntime as ort
import torch.nn.functional as F

from f5_tts.infer.utils_infer import (
    load_vocoder,
    preprocess_ref_audio_text,
    remove_silence_for_generated_wav,
    convert_char_to_pinyin,
    chunk_text,
)
from f5_tts.model.utils import (
    list_str_to_idx,
    default,
    exists,
    lens_to_mask,
    list_str_to_tensor,
    mask_from_frac_lengths,
)
from f5_tts.model.modules import MelSpec

# === Config ===
ONNX_MODEL_PATH = "f5tts.onnx"
target_sample_rate = 24000
hop_length = 256
target_rms = 0.1
mel_dim = 100
mel_spec_type = "vocos"
vocab_file = "/mnt/data1/f5tts/F5-TTS/data/test_char/vocab.txt"  # Adjust this path

# === Load vocoder and ONNX model ===
vocoder = load_vocoder()
onnx_session = ort.InferenceSession(ONNX_MODEL_PATH, providers=["CPUExecutionProvider"])
mel_spec = MelSpec(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100, target_sample_rate=24000)

# === Build vocab map ===
def load_vocab_map(path):
    with open(path, 'r', encoding='utf-8') as f:
        idx_to_char = [line.strip() for line in f.readlines()]
    return {c: i for i, c in enumerate(idx_to_char)}

vocab_char_map = load_vocab_map(vocab_file)

# === Inference ===
def run_onnx_infer(ref_audio_path, ref_text, gen_text, remove_silence=False):
    if not ref_audio_path or not gen_text.strip():
        return None

    audio, sr = torchaudio.load(ref_audio_path)
    if audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0, keepdim=True)
    rms = torch.sqrt(torch.mean(audio ** 2))
    if rms < target_rms:
        audio = audio * target_rms / rms
    if sr != target_sample_rate:
        resampler = torchaudio.transforms.Resample(sr, target_sample_rate)
        audio = resampler(audio)

    audio = audio.to(torch.float32)
    mel = mel_spec(audio)                       # [1, 100, T]
    audio = audio.to(next(mel_spec.parameters()).device)
    mel = mel_spec(audio)

    # cond = mel.permute(0, 2, 1)                 # [1, T, 100]
    cond = mel.permute(0, 2, 1).to(torch.float16)  # [1, T, 100]
   
    T = cond.shape[1]

    if len(ref_text) == 0:
        ref_text = " "

    max_chars = int(len(ref_text.encode("utf-8")) / (audio.shape[-1] / target_sample_rate) * (25 - audio.shape[-1] / target_sample_rate))
    gen_text_batches = chunk_text(gen_text, max_chars=max_chars)

    generated_waves = []
    spectrograms = []

    for i, gen_text_segment in enumerate(gen_text_batches):
        text_list = [ref_text + gen_text_segment]
        final_text_list = convert_char_to_pinyin(text_list)
        tokens = list_str_to_idx(final_text_list, vocab_char_map)
        tokens = torch.tensor(tokens).long()
        x = torch.zeros(1, T, mel_dim, dtype=torch.float16)
        time = torch.tensor([0.5], dtype=torch.float16)
        # x = torch.zeros(1, T, mel_dim)
        mask = torch.ones(1, T, dtype=torch.bool)
        # time = torch.tensor([0.5], dtype=torch.float32)
        # Ensure minimum T to satisfy model's expected input length (e.g., 1024)
        min_required_T = 1024
        current_T = cond.shape[1]
        if current_T < min_required_T:
            pad_amt = min_required_T - current_T
            cond = F.pad(cond, (0, 0, 0, pad_amt), value=0.0)
            x = F.pad(x, (0, 0, 0, pad_amt), value=0.0)
            mask = F.pad(mask, (0, pad_amt), value=False)
            T = cond.shape[1]  # update T after padding

        ort_inputs = {
            "x": x.numpy(),
            "cond": cond.numpy(),
            "text": tokens.numpy(),
            "time": time.numpy(),
            # "drop_audio_cond": np.array([False]),
            # "drop_text": np.array([False]),
            "mask": mask.numpy()
        }

        mel_output = onnx_session.run(["mel_output"], ort_inputs)[0]  # [1, T, mel_dim]
        mel_output = torch.tensor(mel_output).permute(0, 2, 1)        # [1, mel_dim, T]

        generated_wave = vocoder(mel_output)
        if rms < target_rms:
            generated_wave = generated_wave * rms / target_rms

        generated_waves.append(generated_wave.squeeze().cpu().numpy())
        spectrograms.append(mel_output.squeeze().cpu().numpy())

    final_wave = np.concatenate(generated_waves)

    if remove_silence:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            sf.write(f.name, final_wave, target_sample_rate)
            remove_silence_for_generated_wav(f.name)
            final_wave, _ = torchaudio.load(f.name)
        final_wave = final_wave.squeeze().cpu().numpy()

    return (target_sample_rate, final_wave)

# === Gradio App ===
def create_app():
    with gr.Blocks() as app:
        gr.Markdown("# 🗣️ F5-TTS Inference with ONNX Runtime")
        with gr.Row():
            ref_audio = gr.Audio(label="Reference Audio", type="filepath")
            ref_text = gr.Textbox(label="Reference Text (optional)", lines=2)
        gen_text = gr.Textbox(label="Text to Synthesize", lines=3)
        remove_silence = gr.Checkbox(label="Remove Silences", value=False)
        generate_btn = gr.Button("Generate")
        output_audio = gr.Audio(label="Synthesized Output")

        def wrapped_infer(ref_audio, ref_text, gen_text, remove_silence):
            return run_onnx_infer(ref_audio, ref_text, gen_text, remove_silence)

        generate_btn.click(
            wrapped_infer,
            inputs=[ref_audio, ref_text, gen_text, remove_silence],
            outputs=output_audio
        )

    return app

# === CLI Launcher ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860, help="Port to run the Gradio app on")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind the server")
    parser.add_argument("--share", action="store_true", help="Enable Gradio public sharing")
    args = parser.parse_args()
    app = create_app()
    app.launch(server_port=args.port, server_name=args.host, share=args.share)
