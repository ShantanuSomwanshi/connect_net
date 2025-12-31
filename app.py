import os
import torch
import numpy as np
from flask import Flask, render_template, request, jsonify
from game.board import Connect4Board
from models.transformer import ConnectNetTransformer

app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ConnectNetTransformer()
model_path = 'checkpoints/connectnet_e20.pt'

if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/move', methods=['POST'])
def move():
    data = request.json
    board = Connect4Board()
    board.board = np.array(data['board'])
    
    # Check for terminal state before AI move
    status = board.is_terminal()
    if status:
        return jsonify({"board": board.board.tolist(), "winner": status[0], "coords": status[1], "terminal": True})

    # AI Turn
    state = torch.tensor(board.board.flatten(), dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, _ = model(state)
        mask = torch.full((7,), -1e9, device=device)
        for m in board.get_legal_moves(): mask[m] = 0
        ai_move = torch.argmax(logits[0] + mask).item()

    board.current_player = 2
    board.make_move(ai_move)
    status = board.is_terminal()
    
    return jsonify({
        "board": board.board.tolist(),
        "ai_move": ai_move,
        "terminal": status is not None,
        "winner": status[0] if status else 0,
        "coords": status[1] if status else []
    })

if __name__ == '__main__':
    app.run(debug=True)