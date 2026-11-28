import os
import sys
import json
from importlib.resources import files
from pathlib import Path
from tqdm import tqdm
import soundfile as sf
import random
from datasets.arrow_writer import ArrowWriter
import pdb

def process_datasets(dataset_dirs, dataset_name, save_dir):
    result = []
    duration_list = []
    skip_count=0
    text_vocab_set = set()
    
    meta_files = [os.path.join(d, "metadata.txt") for d in dataset_dirs]
    
    # Read metadata from both datasets
    data_lines = []
    for meta_file in meta_files:
        with open(meta_file, "r") as f:
            data_lines.append(f.readlines())
    
    len_0, len_1 = len(data_lines[0]), len(data_lines[1])
    max_len = max(len_0, len_1)
    
    i, j = 0, 0
    p=0
    while p < max_len:
        if i >= len_0:
            i = 0  # Reset index when the shorter dataset reaches its end
        if j >= len_1:
            j = 0  # Reset index when the shorter dataset reaches its end
        
        line1 = data_lines[0][i]
        dataset_dir1 = dataset_dirs[0]
        line2 = data_lines[1][j]
        dataset_dir2 = dataset_dirs[1]
        
        if line1.count("|") != 2: 
            print(line1)
            skip_count += 1  
            i += 1
            continue 
        if line2.count("|") != 2: 
            print(line2)
            skip_count += 1  
            j += 1
            continue    
               
        uttr, text, norm_text = line1.split("|")
        text = text.strip()
        norm_text = norm_text.strip()

        if text.lower()!=norm_text.lower():
            print(f"{text}->{norm_text}")
        # norm_text = norm_text.strip()
        if not uttr.endswith(".wav"):
            uttr += ".wav"
        wav_path = Path(dataset_dir1) / "wav" / uttr
        
        if wav_path.exists():
            duration = sf.info(wav_path).duration
            if 0.4 <= duration <= 30:
                result.append({"audio_path": str(wav_path), "text": norm_text, "duration": duration})
                
                duration_list.append(duration)
                text_vocab_set.update(list(norm_text))
        else:
            print(wav_path)
            i += 1
            skip_count += 1
            continue
        j += 1
        i += 1
        
        
        uttr, text, norm_text = line2.split("|")
        text = text.strip()
        norm_text = norm_text.strip()

        if text.lower()!=norm_text.lower():
            print(f"{text}->{norm_text}")
        norm_text = norm_text.strip()
        if not uttr.endswith(".wav"):
            uttr += ".wav"
        wav_path = Path(dataset_dir2) / "wav" / uttr
        
        
        
        if wav_path.exists():
            duration = sf.info(wav_path).duration
            if 0.4 <= duration <= 30:
                result.append({"audio_path": str(wav_path), "text": norm_text, "duration": duration})
                
                duration_list.append(duration)
                text_vocab_set.update(list(norm_text))
        else:
            print(wav_path)
            j += 1
            skip_count += 1
            continue
        p +=1
        # pdb.set_trace()    
    # pdb.set_trace()
    # Save preprocessed dataset to disk
    if not os.path.exists(f"{save_dir}"):
        os.makedirs(f"{save_dir}")
    print(f"\nSaving to {save_dir} ...")
    
    with ArrowWriter(path=f"{save_dir}/raw.arrow") as writer:
        for line in tqdm(result, desc="Writing to raw.arrow ..."):
            writer.write(line)
    
    with open(f"{save_dir}/duration.json", "w", encoding="utf-8") as f:
        json.dump({"duration": duration_list}, f, ensure_ascii=False)
    
    with open(f"{save_dir}/vocab.txt", "w") as f:
        for vocab in sorted(text_vocab_set):
            f.write(vocab + "\n")
    
    print(f"\nFor {dataset_name}, sample count: {len(result)}")
    print(f"For {dataset_name}, vocab size is: {len(text_vocab_set)}")
    print(f"For {dataset_name}, total {sum(duration_list)/3600:.2f} hours")
    print(f"skipped count {skip_count}")

if __name__ == "__main__":
    tokenizer = "char"
    dataset_dirs = [
        "/mnt/data1/dataprepare/english_merged",
        "/mnt/data1/dataprepare/hindi_merged"
    ]
    dataset_name = f"test_{tokenizer}"
    save_dir = str(files("f5_tts").joinpath("../../")) + f"/data/{dataset_name}"
    print(f"\nPrepare for {dataset_name}, will save to {save_dir}\n")
    
    process_datasets(dataset_dirs, dataset_name, save_dir)
