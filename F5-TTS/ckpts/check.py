import torch
import pdb

def print_model_layers(ckpt_path):
    """
    Loads a checkpoint and prints all layer names with their dimensions
    for both model state dict and EMA model state dict.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    # pdb.set_trace()
    print("Model State Dict Layers and Dimensions:")
    model_sd = ckpt.get("model_state_dict", {})
    for key, value in model_sd.items():
        print(f"{key}: {value.shape if hasattr(value, 'shape') else 'N/A'}")
    
    print("\nEMA Model State Dict Layers and Dimensions:")
    ema_sd = ckpt.get("ema_model_state_dict", {})
    for key, value in ema_sd.items():
        print(f"{key}: {value.shape if hasattr(value, 'shape') else 'N/A'}")

if __name__ == "__main__":
    ckpt_path = "./F5TTS_BASE/model_last.pt"
    print_model_layers(ckpt_path)
