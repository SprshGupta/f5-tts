import streamlit as st
import os
import subprocess
import shutil
import atexit

# Define input and output directories
INPUT_DIR = "input"
OUTPUT_DIR = "output"
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

def cleanup():
    shutil.rmtree(INPUT_DIR, ignore_errors=True)
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)

atexit.register(cleanup)  # Cleanup when app closes

def save_uploaded_file(uploaded_file, save_path):
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

st.title("TTS App")

# Upload Reference Audio
st.subheader("Upload Source Speaker (.wav)")
ref_audio_file = st.file_uploader("Drop .wav file here", key="ref_audio", type=["wav"])
ref_audio_path = os.path.join(INPUT_DIR, "ref_audio.wav")
if ref_audio_file:
    save_uploaded_file(ref_audio_file, ref_audio_path)

ref_text = st.text_input("Source Text", "")    
gen_text = st.text_input("Target Text", "")      

# Select Checkpoint
st.subheader("Select Model File")
checkpoint_dict = {
    "whilter_2": {"ckpt": "/home/ubuntu/11languages.safetensors", "vocab": "/home/ubuntu/vocab.txt"},
    # "whilter_2": {"ckpt": "./F5-TTS/ckpts/model_last.safetensors", "vocab": "./F5-TTS/ckpts/vocab.txt"},
    # "Model B": {"ckpt": "./checkpoints/model_b.pth", "vocab": "./vocab/model_b.vocab"},
}
checkpoint_name = st.selectbox("Select Model File", list(checkpoint_dict.keys()), key="checkpoint")

# Optional Parameters
remove_silence = st.checkbox("Remove Silence at the end of output audio", value=False)
speed = st.slider("Speed of Output Audio", min_value=0.1, max_value=1.0, value=0.5, step=0.1)
fix_duration = st.number_input("Specify the duration of Output Audio in sec", min_value=0.0, value=0.0)
seed = st.number_input("Seed", min_value=0, value=0)

# target_rms = st.number_input("Loudness", min_value=0.0, value=0.0)

if st.button("Submit"):
    if not ref_audio_file:
        st.error("Error: Please upload a reference audio file.")
    elif not ref_text.strip():
        st.error("Error: Please enter text in reference audio.")
    elif not gen_text.strip():
        st.error("Error: Please enter text that you want to convert to audio.")
    else:
        try:
            checkpoint_path = checkpoint_dict[checkpoint_name]["ckpt"]
            vocab_path = checkpoint_dict[checkpoint_name]["vocab"]
            output_file = "generated_voice.wav"
            output_path = os.path.join(OUTPUT_DIR, output_file)
    
            command = [
                "python", "./F5-TTS/src/f5_tts/infer/infer_cli.py",
                "--ckpt_file", checkpoint_path,
                "--vocab_file", vocab_path,
                "--ref_audio", ref_audio_path,
                "--ref_text", ref_text,
                "--gen_text", gen_text,
                "--output_dir", OUTPUT_DIR,
                "--output_file", output_file
            ]
    
            if remove_silence:
                command.append("--remove_silence")
            # if target_rms > 0.0:
            #     command.extend(["--target-rms", str(target_rms)])    
            if speed != 1.0:
                command.extend(["--speed", str(speed)])
            if fix_duration > 0.0:
                command.extend(["--fix-duration", str(fix_duration)])

            if seed > 0:
                command.extend(["--seed", str(seed)])

            
            subprocess.run(command)
            
            st.success("Processing Complete! 🎉")
            st.audio(output_path, format="audio/wav")
            with open(output_path, "rb") as f:
                st.download_button("Download Output", f, file_name=output_file)
        except Exception as e:
            st.error(f"Error: {e}")
    
    # if st.button("Refresh"):
    #     st.rerun()
    #     st.success("App refreshed. Ready for next submission.")
