import torch
import os
import random

def load_vocab(vocab_path):
    invisible_chars = [
        '\u200b', '\u200c', '\u200d', '\u200e', '\u200f', '\uFEFF', '\u2060', '\u2063', '\u0009', '\u000A', '\u000D'
    ]
    
    with open(vocab_path, "r", encoding="utf-8") as f:
            vocab_char_map1 = {}
            for i, char in enumerate(f):
                char = char[:-1]  # Remove newline character
        
                # Skip the invisible characters
                if char in invisible_chars:
                    continue
        
                # Add character to vocab_char_map
                vocab_char_map1[char] = i
    # Make sure space is indexed as 0
    assert vocab_char_map1[" "] == 0, "make sure space is of idx 0 in vocab.txt, cuz 0 is used for unknown char" 
    # Reassign index values to ensure they are in range 1 to vocab_size - 1
    unique_chars = list(vocab_char_map1.keys())
    vocab_char_map = {}
    new_index = 1
    
    for char in unique_chars:
        if char != " ":
            vocab_char_map[char] = new_index
            new_index += 1
    
    # Add space character back with index 0
    vocab_char_map[" "] = 0
    assert vocab_char_map[" "] == 0, "make sure space is of idx 0 in vocab.txt, cuz 0 is used for unknown char" 
    
    # Calculate the new vocab size
    vocab_size = len(vocab_char_map)
    print(vocab_size)
    return vocab_char_map, vocab_size+1

        

def adjust_model_embeddings(ckpt_path, vocab_path):
    seed = 666
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    vocab_char_map, vocab_size = load_vocab(vocab_path)
    
    ckpt = torch.load(ckpt_path, map_location="cpu")
    ema_sd = ckpt.get("ema_model_state_dict", {})
    embed_key_ema = "ema_model.transformer.text_embed.text_embed.weight"
    # mod_sd = ckpt.get("model_state_dict", {})
    # embed_key_mod = "transformer.text_embed.text_embed.weight"
    # old_embed_mod = mod_sd[embed_key_mod]
    old_embed_ema = ema_sd[embed_key_ema]
    
    old_vocab_size, embed_dim = old_embed_ema.shape
    
    def adjust_embeddings(old_embeddings):
        if vocab_size < old_vocab_size:
            new_embeddings = old_embeddings[:vocab_size]
        else:
            new_embeddings = torch.zeros((vocab_size, embed_dim))
            new_embeddings[:old_vocab_size] = old_embeddings[:old_vocab_size]
            new_embeddings[old_vocab_size:] = torch.randn((vocab_size - old_vocab_size, embed_dim))
        print(new_embeddings.shape)    
        return new_embeddings
    
    ema_sd[embed_key_ema] = adjust_embeddings(old_embed_ema)
    # mod_sd[embed_key_mod] = adjust_embeddings(old_embed_mod)
    
    for key, value in ema_sd.items():
        print(f"{key}: {value.shape if hasattr(value, 'shape') else 'N/A'}")

    
    torch.save(ckpt, "./b.pt")
    
    return vocab_size

if __name__ == "__main__":
    ckpt_path = "./F5TTS_BASE/model_1200000.pt"
    vocab_path = "../data/Hien_char/vocab.txt"
    new_vocab_size = adjust_model_embeddings(ckpt_path, vocab_path)
    print(f"Updated embedding size: {new_vocab_size}")
