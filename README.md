# ConnectNet: Transformer-Based Connect 4 AI ♟️🤖

![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![Transformer](https://img.shields.io/badge/Architecture-Transformer-blue)
![Game](https://img.shields.io/badge/Game-Connect%204-yellow)
![Status](https://img.shields.io/badge/Status-Research%20Project-green)

A deep learning project exploring the application of **Transformer architectures** in **zero-sum board games**, specifically **Connect 4**.

---

## 1. Project Overview

**ConnectNet** is an AI engine that utilizes a **Transformer Encoder** to play Connect 4.  
Unlike traditional **Minimax** algorithms that rely on searching a tree of future moves, ConnectNet uses **Self-Attention** to perceive the board state and predict optimal strategies through **pattern recognition**.

### Key Technical Specs

- **Architecture:** Dual-Head Transformer Encoder  
- **Input:** 6 × 7 Grid (Tokenized values: `0–2`)  
- **Output:**  
  - **Policy Head:** 7 columns (move probabilities)  
  - **Value Head:** Win probability  
- **Training Method:** Supervised Learning (Mimicking an Alpha-Beta Expert)

---

## 2. Theoretical Architecture

### A. Input Tokenization & Embedding

The Connect 4 board consists of **42 cells**.  
Each cell can be in one of three states:

- `0` → Empty  
- `1` → Player 1  
- `2` → Player 2  

#### Embeddings

Discrete integers are converted into **high-dimensional vectors**.  
This enables the model to learn hidden semantic relationships between *empty* and *occupied* cells that raw numerical values cannot capture.

---

### B. 2D Spatial Positional Encoding

Standard Transformers are **sequence-agnostic**, meaning they do not inherently understand spatial order.  
In Connect 4, **2D positioning** is crucial for detecting:

- Vertical stacks  
- Horizontal connections  
- Diagonal threats  

#### Implementation

- Inject **2D (row, column) positional information** into embeddings  
- Teaches the model spatial relationships (e.g., *Cell 7 is below Cell 0*)  
- Enables recognition of vertical, horizontal, and diagonal patterns  

---

### C. Multi-Head Self-Attention

This is the **core intelligence** of the model.

- **8 Attention Heads** independently analyze the board  
- Each head specializes in different spatial or strategic relationships  

#### Key Capabilities

- **Relational Mapping:**  
  - One head may focus on vertical clusters  
  - Another may detect horizontal gaps or diagonal threats  

- **Contextual Weighting:**  
  - Critical positions (e.g., *3-in-a-row threats*) receive higher attention  
  - Non-impactful regions (e.g., empty corners) receive less attention  

---

## 3. The Dual-Head System

After passing through multiple Transformer Encoder layers, the network splits into **two specialized heads**:

| Head        | Function           | Mathematical Goal |
|-------------|-------------------|-------------------|
| Policy Head | Move Selection     | Outputs **7 logits** (one per column). The column with the highest score is selected |
| Value Head  | State Evaluation   | Outputs a scalar value in the range **[-1, 1]**, representing board safety |

---

## 4. Directory Structure

```plaintext
connect_net/
├── checkpoints/          # Saved model weights (.pt files)
├── config/               # training_config.yaml (Hyperparameters)
├── data/                 # training_data.pt (Expert game records)
├── game/                 # board.py (Rules, gravity, and win-checks)
├── models/               # Transformer & Spatial Encoding architecture
├── training/             # trainer.py (The training loop logic)
├── logs/                 # TensorBoard event files
├── main.py               # Entry point for training
└── play.py               # Entry point for Human vs. AI games
```

---

## 5. Deployment & Usage

### Installation

```bash
pip install torch numpy tqdm pyyaml tensorboard
```

---

### Training

To train the model from scratch or resume from a checkpoint:

```bash
python main.py
```

---

### Playing Against the AI

To test the current model performance:

```bash
python play.py
```

---

## 6. Training Dynamics Summary

The training process minimizes the **Total Loss**, which is the sum of:

- **Policy Loss**  
  - Measures how much the AI’s predicted move differs from the expert’s move  

- **Value Loss**  
  - Measures how accurately the AI predicts the eventual winner of a given board state  

### Learning Progression

- Early stages: Random or weak play  
- Mid-training: Strategic blocking emerges  
- Later stages:  
  - Attention maps strongly focus on **winning lines**  
  - AI learns trap-setting, threat detection, and long-term positional strategy  

This allows ConnectNet to transition from naive gameplay to **strategic, human-competitive play** without explicit search algorithms.

---

## 7. Research Motivation (Additional Context)

This project explores whether **attention-based models** can internalize:
- Game rules implicitly  
- Spatial reasoning without convolution  
- Strategic foresight without tree search  

ConnectNet treats the board as a *structured perception problem* rather than a *search problem*.

---

## 8. Future Extensions (Non-Intrusive)

*(Does not alter current implementation)*

- Self-play reinforcement learning (AlphaZero-style)
- Attention map visualization for interpretability
- Larger board generalization (NxM Connect variants)
- Model distillation for faster inference

---

## Summary

**ConnectNet demonstrates that Transformer-based architectures, when equipped with spatial encoding and dual-head outputs, can effectively model strategic reasoning in zero-sum board games like Connect 4—purely through pattern learning and attention mechanisms.**
