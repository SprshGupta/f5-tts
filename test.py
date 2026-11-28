import os
import subprocess
import shutil
import pandas as pd
import random
import boto3
import time

# Define input and output directories
# INPUT_DIR = "input"
OUTPUT_DIR = "output"
# os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# AWS S3 Configuration
S3_BUCKET = "company-garden"
S3_PREFIX = "f5-qa/"
s3_client = boto3.client("s3")

# Dictionary for reference audio and text
ref_audio_dict = {
    "speaker_1": "1.wav",
    # Add more speakers as needed
}
ref_text_dict = {
    "speaker_1": "हैलो वैन्कट, इन तीन पर्सनलाइज्ड फीचर्स के साथ",
    # Add more speakers as needed
}

# Dictionary for model checkpoints
checkpoint_dict = {
    "hi-en.pth": {"ckpt": "./F5-TTS/ckpts/F5TTS_BASE/model_last.safetensors", "vocab": "./F5-TTS/data/test_char/vocab.txt"},
}

# Read input Excel file
excel_path = "names.xlsx"
df = pd.read_excel(excel_path)

# Check if required column exists
# print(df.info())
if "hindi name" not in df.columns:
    raise ValueError("Error: The Excel file must have a column named 'gen_text'")

# Iterate over each row and process text
a=0
for index, row in df.iterrows():
    # gen_text = str(row["NAMES"]).strip()
    gen_text = " हे " + str(row["hindi name"]).strip() + " यू मस्ट बी रनिंग लो "
    if not gen_text:
        print(f"Skipping row {index} due to empty 'gen_text'")
        continue

    speaker = random.choice(list(ref_audio_dict.keys()))  # Pick a random speaker
    ref_audio_path = ref_audio_dict.get(speaker, "")
    ref_text = ref_text_dict.get(speaker, "")
    checkpoint_name = "hi-en.pth"

    checkpoint_path = checkpoint_dict[checkpoint_name]["ckpt"]
    vocab_path = checkpoint_dict[checkpoint_name]["vocab"]
    output_file = gen_text.replace(" ", "_") + ".wav"
    output_path = os.path.join(OUTPUT_DIR, output_file)
    # start_time = time.time()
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
    
    
    try:
        # start_time = time.time()
        start = time.perf_counter()
        subprocess.run(command, check=True)
        end = time.perf_counter()
        # end_time = time.time()
        print(f"Execution time: {end:.4f} - {start:.4f} = {end - start:.4f} seconds")
        print(f"Generated: {output_file} using {speaker}")
        # break
        # # Upload to S3
        # s3_key = S3_PREFIX + output_file
        # s3_client.upload_file(output_path, S3_BUCKET, s3_key)

        # # Generate S3 URL
        # s3_url = f"https://{S3_BUCKET}.s3.amazonaws.com/{s3_key}"
        # print(f"Uploaded to S3: {s3_url}")

        # # Write back to Excel
        # df.at[index, "f5 tts link"] = s3_url
        

    except subprocess.CalledProcessError as e:
        print(f"Error processing '{gen_text}': {e}")

# Save the updated Excel file
# df.to_excel(excel_path, index=False)
print("Processing complete! Updated Excel file with S3 links.")
