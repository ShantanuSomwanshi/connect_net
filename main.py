import os
import sys
import torch
import yaml
from pathlib import Path

# Add the project root to sys.path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from models.transformer import ConnectNetTransformer
from training.trainer import run_training

def main():
    # 1. Load configuration
    config_path = Path("config/training_config.yaml")
    if not config_path.exists():
        print(f"Error: Configuration file not found at {config_path}")
        return

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # 2. Setup device and directories
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path("checkpoints").mkdir(exist_ok=True)
    
    print(f"Running ConnectNet on: {device}")

    # 3. Initialize Model with config parameters
    model = ConnectNetTransformer(
        d_model=config['model']['d_model'],
        n_heads=config['model']['n_heads'],
        n_layers=config['model']['n_layers'],
        d_ff=config['model']['d_ff'],
        dropout=config['model']['dropout']
    )

    # --- RESUME LOGIC START ---
    checkpoint_path = Path("checkpoints/connectnet_e10.pt")
    if checkpoint_path.exists():
        print(f"--- Found checkpoint: {checkpoint_path}. Resuming from Epoch 11 ---")
        # Load the saved state dictionary into the model
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        print("--- No checkpoint found. Starting from scratch (Epoch 1) ---")
    # --- RESUME LOGIC END ---

    # 4. Launch Training Loop
    try:
        # We keep the total epochs at 50 or 100
        # The trainer will continue saving files: e20.pt, e30.pt, etc.
        run_training(
            model=model, 
            data_path='data/training_data.pt', 
            epochs=config['training'].get('num_epochs', 50)
        )
    except FileNotFoundError:
        print("Error: training_data.pt not found. Please run training/data_generation.py first.")
    except Exception as e:
        print(f"An error occurred during training: {e}")

if __name__ == "__main__":
    main()