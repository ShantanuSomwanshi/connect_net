import torch
import numpy as np
import os
from tqdm import tqdm
from game.board import Connect4Board
from game.minimax import AlphaBetaAgent
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def generate_data(num_games=100000, save_path='data/training_data.pt'):
    all_states = []
    all_policies = []
    all_values = []
    
    agent = AlphaBetaAgent(depth=4) 
    
    for game_idx in tqdm(range(num_games), desc="Generating Games"):
        board = Connect4Board()
        game_history = []
        
        while not board.is_terminal():
            # Store state before move
            current_state = board.board.flatten().copy()
            
            # FIX: Pass the 'board' object, not 'board.board'
            column, _ = agent.minimax(board, agent.depth, -np.inf, np.inf, True)
            
            policy = np.zeros(7)
            policy[column] = 1.0
            
            game_history.append({
                'state': current_state,
                'policy': policy,
                'player': board.current_player
            })
            
            board.make_move(column)
        
        # Calculate final outcome
        winner = 0
        if board.check_win(1): winner = 1
        elif board.check_win(2): winner = 2
        
        for turn in game_history:
            all_states.append(turn['state'])
            all_policies.append(turn['policy'])
            
            if winner == 0:
                all_values.append(0.0)
            elif winner == turn['player']:
                all_values.append(1.0)
            else:
                all_values.append(-1.0)

    # Save to disk
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        'states': torch.tensor(np.array(all_states), dtype=torch.long),
        'policies': torch.tensor(np.array(all_policies), dtype=torch.float32),
        'values': torch.tensor(np.array(all_values), dtype=torch.float32).unsqueeze(1)
    }, save_path)
    print(f"\nSaved {len(all_states)} samples to {save_path}")

if __name__ == "__main__":
    generate_data(num_games=1000) # Start with 1,000 to verify speed