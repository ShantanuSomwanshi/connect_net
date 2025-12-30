import os
import sys
import torch
import numpy as np

# Ensure root is in path so Python can find 'game' and 'models' folders
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from game.board import Connect4Board
from models.transformer import ConnectNetTransformer

def print_board(board_array):
    """Custom function to display the board safely."""
    print("\n  0 1 2 3 4 5 6")
    print(" ---------------")
    for row in board_array:
        # 0 = empty (.), 1 = You (O), 2 = AI (X)
        row_str = "| " + " ".join(['.' if x == 0 else ('O' if x == 1 else 'X') for x in row]) + " |"
        print(row_str)
    print(" ---------------")

def play_vs_ai(model_path='checkpoints/connectnet_e10.pt'):
    # 1. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. Initialize Model architecture
    model = ConnectNetTransformer()
    
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Please wait for the trainer to save Epoch 10!")
        return

    # 3. Load the saved weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    board = Connect4Board()
    print("\n--- ConnectNet AI Game Started ---")
    print("You: Player 1 (O) | AI: Player 2 (X)")

    while not board.is_terminal():
        # Display the board using our fixed print function
        print_board(board.board)
        
        if board.current_player == 1:
            move = -1
            legal_moves = board.get_legal_moves()
            while move not in legal_moves:
                try:
                    move = int(input(f"\nYour move (Legal columns: {legal_moves}): "))
                except ValueError:
                    print("Please enter a column number.")
        else:
            # AI Turn: Prepare board for Transformer input
            state = torch.tensor(board.board.flatten(), dtype=torch.long, device=device).unsqueeze(0)
            
            with torch.no_grad():
                logits, value = model(state)
                
                # Apply Move Masking: Force AI to choose only legal columns
                legal_moves = board.get_legal_moves()
                mask = torch.full((7,), -1e9, device=device)
                for m in legal_moves:
                    mask[m] = 0
                
                masked_logits = logits[0] + mask
                move = torch.argmax(masked_logits).item()
            
            # Use the Value Head to show AI's confidence
            win_prob = (torch.tanh(value).item() + 1) / 2 * 100
            print(f"\nAI chose column: {move} (Confidence: {win_prob:.1f}%)")

        board.make_move(move)

    # Final Result
    print_board(board.board)
    if board.check_win(1):
        print("\n*** You beat the AI! ***")
    elif board.check_win(2):
        print("\n*** The AI wins! ***")
    else:
        print("\n*** It's a Draw! ***")

if __name__ == "__main__":
    play_vs_ai('checkpoints/connectnet_e10.pt')