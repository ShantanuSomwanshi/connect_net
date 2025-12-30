import os
import sys
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Ensure the root directory is in the path to find 'models' and 'game'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.transformer import ConnectNetTransformer
from game.board import Connect4Board

def get_attention_map(model, state_tensor):
    """
    Extracts attention weights from the Transformer's encoder layers.
    Note: This assumes your Transformer implementation returns attention weights.
    """
    model.eval()
    with torch.no_grad():
        # We perform a forward pass specifically to capture attention
        # This requires the 'forward' method in transformer.py to return weights
        policy, value, attn_weights = model(state_tensor, return_attn=True)
    return attn_weights

def visualize_board_attention(model_path, layer_idx=0, head_idx=0):
    """
    Visualizes what the AI is 'looking at' on a sample board.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Model
    model = ConnectNetTransformer()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    
    # 2. Create a test scenario (e.g., a vertical threat)
    board = Connect4Board()
    board.make_move(3) # Player 1
    board.make_move(0) # AI
    board.make_move(3) # Player 1
    board.make_move(1) # AI
    board.make_move(3) # Player 1 - Vertical threat at col 3
    
    state = torch.tensor(board.board.flatten(), dtype=torch.long, device=device).unsqueeze(0)
    
    # 3. Get Attention
    # This example assumes you've updated your Transformer to return weights
    # If not, this serves as the template for Phase 7 implementation.
    try:
        logits, value, attn_list = model(state, return_attention=True)
        attention = attn_list[layer_idx][0, head_idx].cpu().numpy()
    except TypeError:
        print("Update your Transformer's forward() to: return policy, value, attn_weights")
        return

    # 4. Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot Board State
    sns.heatmap(board.board, annot=True, fmt="d", cmap="YlGnBu", ax=ax1, cbar=False)
    ax1.set_title("Connect 4 Board State")
    
    # Plot Attention Heatmap
    sns.heatmap(attention, cmap="viridis", ax=ax2)
    ax2.set_title(f"Attention (Layer {layer_idx}, Head {head_idx})")
    
    plt.show()

if __name__ == "__main__":
    # Path to one of your saved checkpoints
    visualize_board_attention('checkpoints/connectnet_e50.pt')