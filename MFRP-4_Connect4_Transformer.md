# MFRP-4: Training a Transformer from Scratch for Connect 4

## 🎯 Project Overview
**Project Name:** ConnectNet - A Self-Learning Transformer for Connect 4  
**Difficulty Level:** Advanced  
**Estimated Duration:** 4–5 Weeks  
**Prerequisites:** Completed MFRP-1, MFRP-2, and MFRP-3 (Tic Tac Toe)

---

## 📋 Executive Summary
In this MFRP, you will scale your understanding of Transformer architectures to a **6×7 grid**.  
Unlike Tic Tac Toe, Connect 4 introduces **gravity**, meaning the board is not a flat sequence but a series of vertical stacks.

You will implement a Transformer that must learn:
- Game rules
- Gravity-based constraints
- Long-range spatial dependencies

### What Makes This Different from Tic Tac Toe

| Aspect | MFRP-3 (Tic Tac Toe) | MFRP-4 (Connect 4) |
|------|---------------------|------------------ |
| Grid Size | 9 slots (3×3) | 42 slots (6×7) |
| Game Physics | Place anywhere empty | Gravity-based stacking |
| Action Space | 9 squares | 7 columns |
| Complexity | ~5,500 legal states | ~4.5 trillion legal states |

---

## 🎓 Learning Objectives
By completing this project, you will:

1. Implement **Scaled Dot-Product Attention** for 42-token sequences  
2. Build **Multi-Head Attention** to track vertical, horizontal, and diagonal threats  
3. Create **2D Spatial Positional Encoding** for grid coordinates  
4. Assemble complete **Transformer Encoder blocks**  
5. Design **self-play training loops** (AlphaGo-style)  
6. Debug and visualize neural network internals on a 2D grid  

---

## 🛠️ Phase 1: Environment & Config (Days 1–5)

### 1.1 Configuration (`config/training_config.yaml`)
The model requires more **depth** and **width** to handle Connect 4 complexity.

```yaml
model:
  d_model: 128
  n_heads: 8
  n_layers: 4
  d_ff: 512
  dropout: 0.1
  positional_encoding: "spatial_2d"

training:
  batch_size: 256
  learning_rate: 0.0005
  num_optimal_games: 100000
```

---

## 🎮 Phase 2: Game Engine & Gravity Logic (Days 6–8)

### 2.1 Gravity Implementation (`game/board.py`)

```python
def is_valid_column(board, col):
    return board[0][col] == 0

def get_legal_moves(board):
    return [c for c in range(7) if is_valid_column(board, c)]

def get_next_open_row(board, col):
    for r in range(5, -1, -1):
        if board[r][col] == 0:
            return r
    return None

def make_move(board, col, player):
    row = get_next_open_row(board, col)
    if row is not None:
        board[row][col] = player
        return True
    return False
```

### 2.2 Heuristic Baseline
- Alpha-Beta pruning
- Depth: 6–8
- Heuristic evaluation for 3-in-a-row threats

---

## 🧠 Phase 3: Transformer Architecture (Days 9–14)

### 3.1 2D Spatial Positional Encoding
- Row embeddings (0–5)
- Column embeddings (0–6)
- Final encoding = row + column

### 3.2 Action Head
- Policy Head: `nn.Linear(d_model, 7)`
- Value Head: predicts win probability (−1 to 1)

---

## 📊 Phase 4: Data Generation (Days 15–16)
- Optimal games (50k Alpha-Beta)
- Random games
- Self-play once accuracy >60%

---

## 🏋️ Phase 5: Training (Days 17–20)
- Policy loss: Cross-Entropy
- Value loss: Mean Squared Error

---

## 📈 Phase 7: Evaluation & Visualization (Days 23–25)
- Attention heatmaps
- Threat recognition validation

---

## ✅ Deliverables Checklist
- [ ] board.py
- [ ] spatial_encoding.py
- [ ] model.py
- [ ] Training logs
- [ ] Final evaluation report
